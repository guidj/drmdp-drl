"""
RRD: Randomized Return Decomposition.

A transition MLP scores single transitions. Each completed episode of length
$T$ and return $G$ supplies the target $G/T$ for the mean prediction over a
random subset $I$ of $K$ of its transitions:

    loss = (G/T - (1/K) sum_{t in I} R(s_t, a_t, s_t - s_{t+1}))^2

The subset mean is unbiased for the episode mean, so the loss needs $K$
forward passes per episode instead of $T$. The reference implementation
(Stilwell-Git/Randomized-Return-Decomposition, ``algorithm/rrd.py`` and
``algorithm/replay_buffer/mujoco_buffer/rrd_buffer.py``) regresses the subset
mean on $G/T$ and draws episodes with probability proportional to length; the
paper's objective squares the error on the return scale, which weights each
episode by $T^2$.
"""

import dataclasses
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from drmdp.control import base


class _RNetwork(nn.Module):
    """Feedforward MLP scoring one transition.

    Args:
        obs_dim: Observation dimension.
        action_dim: Action dimension.
        hidden_dim: Hidden layer width.
        num_hidden_layers: Number of hidden layers.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        input_dim = 2 * obs_dim + action_dim
        layers: List[nn.Module] = []
        layer_in = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(layer_in, hidden_dim))
            layers.append(nn.ReLU())
            layer_in = hidden_dim
        self._layers = nn.Sequential(*layers)
        self._final = nn.Linear(layer_in, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        next_observations: torch.Tensor,
    ) -> torch.Tensor:
        """Score a batch of transitions.

        Args:
            observations: Shape (B, obs_dim).
            actions: Shape (B, action_dim).
            next_observations: Shape (B, obs_dim).

        Returns:
            Shape (B, 1) scores.
        """
        combined = torch.cat(
            [observations, actions, observations - next_observations], dim=-1
        )
        rewards: torch.Tensor = self._final(self._layers(combined))
        return rewards


@dataclasses.dataclass(frozen=True)
class _Episode:
    """A completed episode retained for training.

    Attributes:
        observations: Shape (T, obs_dim).
        actions: Shape (T, action_dim).
        next_observations: Shape (T, obs_dim); the last entry is the terminal
            observation read before the environment reset.
        episode_return: $G$, the sum of the rewards the policy received.
    """

    observations: np.ndarray
    actions: np.ndarray
    next_observations: np.ndarray
    episode_return: float


class RRDRewardModel(base.RewardModel):
    """Randomized return decomposition reward model.

    Attributes:
        uses_replay_actions: True. Predictions are queried from SAC's replay
            batch, so fitting reads the same action values the batch carries.
        subset_size: $K$, the number of transitions scored per episode.
        episodes_per_step: Episodes drawn per optimizer step, four in the
            reference (a 256-transition batch of 64-transition subsets).
        training_steps: Optimizer steps run per ``update`` call. None (the
            default) runs one step per transition the call delivers, matching
            the reference's one reward step per SAC update per env step.
        max_pool_steps: Transition budget of the episode pool; the oldest
            episodes are dropped first.
    """

    uses_replay_actions = True

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        learning_rate: float = 3e-4,
        subset_size: int = 64,
        episodes_per_step: int = 4,
        training_steps: Optional[int] = None,
        max_pool_steps: int = 1_000_000,
        seed: Optional[int] = None,
        device: str = "auto",
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._device = base.resolve_device(device)
        self._net = _RNetwork(obs_dim, action_dim, hidden_dim, num_hidden_layers).to(
            self._device
        )
        self._optimizer = torch.optim.Adam(self._net.parameters(), lr=learning_rate)
        self._subset_size = subset_size
        self._episodes_per_step = episodes_per_step
        self._training_steps = training_steps
        self._max_pool_steps = max_pool_steps
        self._rng = np.random.default_rng(seed)
        self._pool: List[_Episode] = []
        self._pool_steps = 0

    def predict(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Raise: this model needs successor observations.

        A reward here is a function of $(s_t, a_t, s_t - s_{t+1})$, so a batch
        without successors has no defined prediction. Call
        ``predict_transitions`` instead.

        Args:
            observations: Unused.
            actions: Unused.
            terminals: Unused.

        Raises:
            ValueError: Always.
        """
        del observations, actions, terminals
        raise ValueError(
            "RRDRewardModel scores (s, a, s - s_next) transitions; "
            "predict_transitions is required"
        )

    def predict_transitions(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: Optional[np.ndarray],
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Score a batch of transitions.

        Args:
            observations: Shape (T, obs_dim).
            actions: Shape (T, action_dim).
            next_observations: Shape (T, obs_dim).
            terminals: Shape (T,); unused, since the successor identifies the
                transition.

        Returns:
            Per-step reward estimates, shape (T,), dtype float32.

        Raises:
            ValueError: If ``next_observations`` is None.
        """
        del terminals
        if next_observations is None:
            raise ValueError(
                "RRDRewardModel scores (s, a, s - s_next) transitions; "
                "successor observations are required"
            )
        preds = self._score(observations, actions, next_observations)
        scored: np.ndarray = preds.cpu().numpy().astype(np.float32)
        return scored

    def update(
        self,
        trajectories: Sequence[base.Trajectory],
    ) -> Mapping[str, float]:
        """Train the transition network on randomized subsets of each episode.

        Args:
            trajectories: Completed episodes to learn from.

        Returns:
            Metrics: pool_episodes, pool_steps, training_steps, reward_loss
            (the loss of the last optimizer step).

        Raises:
            ValueError: If a trajectory carries no successor observations.
        """
        for trajectory in trajectories:
            if trajectory.next_observations is None:
                raise ValueError(
                    "RRDRewardModel cannot fit a trajectory without successor "
                    "observations"
                )
            self._pool.append(
                _Episode(
                    observations=trajectory.observations,
                    actions=trajectory.fitting_actions,
                    next_observations=trajectory.next_observations,
                    episode_return=trajectory.episode_return,
                )
            )
            self._pool_steps += len(trajectory.observations)
        self._evict()

        if not self._pool:
            return {
                "pool_episodes": 0.0,
                "pool_steps": 0.0,
                "training_steps": 0.0,
                "reward_loss": 0.0,
            }

        training_steps = (
            sum(len(trajectory.observations) for trajectory in trajectories)
            if self._training_steps is None
            else self._training_steps
        )
        reward_loss = 0.0
        for _ in range(training_steps):
            observations, actions, next_observations, targets = self._sample_batch()
            subset_mean = self._net(observations, actions, next_observations)
            subset_mean = subset_mean.squeeze(-1).mean(dim=1)
            loss = F.mse_loss(subset_mean, targets)
            self._optimizer.zero_grad()
            loss.backward()
            self._optimizer.step()
            reward_loss = float(loss.item())

        return {
            "pool_episodes": float(len(self._pool)),
            "pool_steps": float(self._pool_steps),
            "training_steps": float(training_steps),
            "reward_loss": reward_loss,
        }

    def _sample_batch(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw episodes in proportion to length and one subset from each.

        Returns:
            observations, actions, next_observations of shape
            (E, K, dim) and targets of shape (E,).
        """
        lengths = np.array(
            [len(ep.observations) for ep in self._pool], dtype=np.float64
        )
        weights = lengths / lengths.sum()
        count = min(self._episodes_per_step, len(self._pool))
        episode_indices = self._rng.choice(len(self._pool), size=count, p=weights)

        observations = np.empty(
            (count, self._subset_size, self._obs_dim), dtype=np.float32
        )
        actions = np.empty(
            (count, self._subset_size, self._action_dim), dtype=np.float32
        )
        next_observations = np.empty_like(observations)
        targets = np.empty(count, dtype=np.float32)

        for row, episode_idx in enumerate(episode_indices):
            episode = self._pool[episode_idx]
            steps = self._sample_indices(len(episode.observations))
            observations[row] = episode.observations[steps]
            actions[row] = episode.actions[steps]
            next_observations[row] = episode.next_observations[steps]
            targets[row] = episode.episode_return / len(episode.observations)

        return (
            torch.from_numpy(observations).to(self._device),
            torch.from_numpy(actions).to(self._device),
            torch.from_numpy(next_observations).to(self._device),
            torch.from_numpy(targets).to(self._device),
        )

    def _sample_indices(self, episode_length: int) -> np.ndarray:
        """Draw K indices from one episode, with replacement only if T < K."""
        indices = self._rng.choice(
            episode_length,
            size=self._subset_size,
            replace=self._subset_size > episode_length,
        )
        return np.asarray(indices, dtype=np.int64)

    def _score(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: np.ndarray,
    ) -> torch.Tensor:
        """Score transitions without gradient tracking, restoring train mode."""
        was_training = self._net.training
        self._net.eval()
        with torch.no_grad():
            preds = self._net(
                torch.from_numpy(
                    np.ascontiguousarray(observations, dtype=np.float32)
                ).to(self._device),
                torch.from_numpy(np.ascontiguousarray(actions, dtype=np.float32)).to(
                    self._device
                ),
                torch.from_numpy(
                    np.ascontiguousarray(next_observations, dtype=np.float32)
                ).to(self._device),
            ).squeeze(-1)
        if was_training:
            self._net.train()
        sampled: torch.Tensor = preds
        return sampled

    def _evict(self) -> None:
        """Drop oldest episodes until the pool fits its transition budget."""
        while self._pool_steps > self._max_pool_steps and len(self._pool) > 1:
            dropped = self._pool.pop(0)
            self._pool_steps -= len(dropped.observations)
