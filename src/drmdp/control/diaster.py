"""
Diaster: sub-trajectory decomposition of episodic returns.

A shared GRU scores any sub-trajectory. For a cut point $c$ of an episode
$\tau$ of length $T$ and return $G$, the two sides satisfy

    U(tau_{:c+1}) + U(tau_{c+1:}) = G

and the score network is fitted on that identity with the sides encoded
separately, each from a fresh hidden state. The score is stochastic: the head
emits a mean and a log-variance, and a standard normal draw is scaled by the
standard deviation.

A Markov MLP then learns per-step rewards from the score differences. One
ordered pass gives $U(\tau_{:t+1})$ for every $t$; the estimate at the last
valid position is replaced by $G$ (terminal anchoring) and

    r_t = U(tau_{:t+1}) - U(tau_{:t}),    U(tau_{:0}) = 0

is regressed on $(s_t, a_t)$. The differences are detached, so the MLP does
not back-propagate into the GRU. Ordinary replay sampling runs only the MLP.

Follows HxLyn3/Diaster at 65bc02f: ``component/reward.py`` (``RNNReward``,
``MLPReward``) and ``agent/diaster_ac.py`` (``learn_sub_reward_from``,
``learn_step_reward_from``).
"""

import dataclasses
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from drmdp.control import base


class _SubTrajectoryScore(nn.Module):
    """GRU scoring a (state, action) sequence, with a stochastic scalar head.

    Args:
        input_dim: Observation plus action dimension.
        hidden_dim: GRU width.
        num_layers: Number of stacked GRU layers.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self._gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self._head = nn.Linear(hidden_dim, 2)
        self.logvar_max = nn.Parameter(torch.full((1,), 0.5))
        self.logvar_min = nn.Parameter(torch.full((1,), -10.0))

    def forward(
        self,
        inputs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score every prefix of the input sequence.

        Args:
            inputs: Shape (B, T, input_dim).
            hidden: GRU hidden state to continue from, or None to start fresh.

        Returns:
            Scores of shape (B, T) and the final hidden state. Each entry is
            a draw from the head's normal distribution, scaled so the gradient
            reaches both the mean and the log-variance.
        """
        outputs, hidden = self._gru(inputs, hidden)
        mean, logvar = torch.chunk(self._head(outputs), 2, dim=-1)
        logvar = _soft_clamp(logvar, self.logvar_min, self.logvar_max)
        std = torch.exp(0.5 * logvar)
        scores = mean + torch.randn_like(mean) * std
        return scores.squeeze(-1), hidden


class _StepRewardNetwork(nn.Module):
    """Feedforward MLP mapping (state, action) to a per-step reward.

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
        layers: List[nn.Module] = []
        layer_in = obs_dim + action_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(layer_in, hidden_dim))
            layers.append(nn.ReLU())
            layer_in = hidden_dim
        self._layers = nn.Sequential(*layers)
        self._final = nn.Linear(layer_in, 1)

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Predict rewards for a batch of (state, action) pairs."""
        combined = torch.cat([observations, actions], dim=-1)
        rewards: torch.Tensor = self._final(self._layers(combined))
        return rewards


@dataclasses.dataclass(frozen=True)
class _Episode:
    """A completed episode retained for fitting.

    Attributes:
        observations: Shape (T, obs_dim).
        actions: Shape (T, action_dim).
        episode_return: $G$, the sum of the rewards the policy received.
    """

    observations: np.ndarray
    actions: np.ndarray
    episode_return: float


@dataclasses.dataclass(frozen=True)
class _Batch:
    """A padded batch of episodes.

    Attributes:
        sequences: (state, action) pairs, shape (B, T_max, obs_dim + action_dim).
        observations: Shape (B, T_max, obs_dim).
        actions: Shape (B, T_max, action_dim).
        mask: 1.0 on real steps and 0.0 on padding, shape (B, T_max).
        lengths: Episode lengths, shape (B,).
        returns: Scaled and shifted episode returns, shape (B,).
    """

    sequences: torch.Tensor
    observations: torch.Tensor
    actions: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor
    returns: torch.Tensor


class DiasterRewardModel(base.RewardModel):
    """Sub-trajectory decomposition reward model.

    Attributes:
        uses_replay_actions: True. Predictions are queried from SAC's replay
            batch, so fitting reads the same action values the batch carries.
        subtraj_score_steps: Optimizer steps on the sub-trajectory score
            network per ``update`` call, each drawing a fresh cut. None (the
            default) runs one per padded time step of the batch, as the
            reference does.
        step_updates: Optimizer steps on the step-reward MLP per call; None
            runs one per padded time step, as the reference does.
        episodes_per_batch: Episodes per score or MLP step.
        return_scale: Divisor applied to $G$ before fitting.
        return_shift: Offset added to $G$ after scaling.
    """

    uses_replay_actions = True

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 1,
        step_hidden_dim: int = 256,
        step_hidden_layers: int = 2,
        learning_rate: float = 3e-4,
        subtraj_score_steps: Optional[int] = None,
        step_updates: Optional[int] = None,
        episodes_per_batch: int = 64,
        return_scale: float = 1.0,
        return_shift: float = 0.0,
        max_buffer_size: int = 500,
        seed: Optional[int] = None,
        device: str = "auto",
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._device = base.resolve_device(device)
        self._score_net = _SubTrajectoryScore(
            obs_dim + action_dim, hidden_dim, num_layers
        ).to(self._device)
        self._step_net = _StepRewardNetwork(
            obs_dim, action_dim, step_hidden_dim, step_hidden_layers
        ).to(self._device)
        self._score_optimizer = torch.optim.Adam(
            self._score_net.parameters(), lr=learning_rate
        )
        self._step_optimizer = torch.optim.Adam(
            self._step_net.parameters(), lr=learning_rate
        )
        self._subtraj_score_steps = subtraj_score_steps
        self._step_updates = step_updates
        self._episodes_per_batch = episodes_per_batch
        self._return_scale = return_scale
        self._return_shift = return_shift
        self._max_buffer_size = max_buffer_size
        self._rng = np.random.default_rng(seed)
        self._buffer: List[_Episode] = []

    def predict(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Return per-step reward estimates from the step-reward MLP.

        Args:
            observations: Shape (T, obs_dim).
            actions: Shape (T, action_dim).
            terminals: Shape (T,); unused, the MLP is Markovian.

        Returns:
            Per-step reward estimates, shape (T,), dtype float32.
        """
        del terminals
        was_training = self._step_net.training
        self._step_net.eval()
        with torch.no_grad():
            preds = self._step_net(
                torch.from_numpy(
                    np.ascontiguousarray(observations, dtype=np.float32)
                ).to(self._device),
                torch.from_numpy(np.ascontiguousarray(actions, dtype=np.float32)).to(
                    self._device
                ),
            ).squeeze(-1)
        if was_training:
            self._step_net.train()
        predictions: np.ndarray = preds.cpu().numpy().astype(np.float32)
        return predictions

    def update(
        self,
        trajectories: Sequence[base.Trajectory],
    ) -> Mapping[str, float]:
        """Fit the score network on episode cuts, then the MLP on its differences.

        Args:
            trajectories: Completed episodes to learn from.

        Returns:
            Metrics: buffer_size, training_steps, score_loss, step_loss. Each
            loss is the mean over the optimizer steps of the call.
        """
        self._buffer.extend(
            _Episode(
                observations=trajectory.observations,
                actions=trajectory.fitting_actions,
                episode_return=trajectory.episode_return,
            )
            for trajectory in trajectories
        )
        if len(self._buffer) > self._max_buffer_size:
            self._buffer = self._buffer[-self._max_buffer_size :]

        if not self._buffer:
            return {
                "buffer_size": 0.0,
                "training_steps": 0.0,
                "score_loss": 0.0,
                "step_loss": 0.0,
            }

        # One episode batch feeds both stages, as in the reference.
        batch = self._sample_batch()
        padded_length = int(batch.sequences.shape[1])
        subtraj_score_steps = (
            padded_length
            if self._subtraj_score_steps is None
            else self._subtraj_score_steps
        )
        step_updates = (
            padded_length if self._step_updates is None else self._step_updates
        )
        score_losses = [self._fit_scores(batch) for _ in range(subtraj_score_steps)]

        differences = self._ordered_differences(batch)
        step_losses = [
            self._fit_step_rewards(batch, differences) for _ in range(step_updates)
        ]

        return {
            "buffer_size": float(len(self._buffer)),
            "training_steps": float(subtraj_score_steps + step_updates),
            "score_loss": float(np.mean(score_losses)),
            "step_loss": float(np.mean(step_losses)),
        }

    def _sample_batch(self) -> _Batch:
        """Draw episodes and pad their (state, action) sequences to one length."""
        count = min(self._episodes_per_batch, len(self._buffer))
        episode_indices = self._rng.choice(len(self._buffer), size=count, replace=False)
        episodes = [self._buffer[episode_idx] for episode_idx in episode_indices]
        lengths = np.array([len(episode.observations) for episode in episodes])
        max_length = int(lengths.max())

        sequences = np.zeros(
            (count, max_length, self._obs_dim + self._action_dim), dtype=np.float32
        )
        mask = np.zeros((count, max_length), dtype=np.float32)
        observations = np.zeros((count, max_length, self._obs_dim), dtype=np.float32)
        actions = np.zeros((count, max_length, self._action_dim), dtype=np.float32)
        returns = np.empty(count, dtype=np.float32)

        for row, episode in enumerate(episodes):
            length = len(episode.observations)
            observations[row, :length] = episode.observations
            actions[row, :length] = episode.actions
            sequences[row, :length] = np.concatenate(
                [episode.observations, episode.actions], axis=-1
            )
            mask[row, :length] = 1.0
            returns[row] = episode.episode_return / self._return_scale

        return _Batch(
            sequences=torch.from_numpy(sequences).to(self._device),
            observations=torch.from_numpy(observations).to(self._device),
            actions=torch.from_numpy(actions).to(self._device),
            mask=torch.from_numpy(mask).to(self._device),
            lengths=torch.from_numpy(lengths.astype(np.int64)).to(self._device),
            returns=torch.from_numpy(returns + self._return_shift).to(self._device),
        )

    def _fit_scores(self, batch: _Batch) -> float:
        """One optimizer step on the one-cut identity $U(prefix) + U(suffix) = G$.

        Both sides start from a fresh hidden state, as in the reference. A cut
        at the last position of the padded batch leaves the suffix empty and
        reduces the target to $U$ of the whole episode.
        """
        max_length = batch.sequences.shape[1]
        cut = int(self._rng.integers(0, max_length))
        rows = torch.arange(len(batch.lengths), device=self._device)
        has_suffix = batch.lengths > cut + 1

        self._score_net.train()
        prefix_scores, _ = self._score_net(batch.sequences[:, : cut + 1])
        prefix_scores = prefix_scores * batch.mask[:, : cut + 1]
        prefix_end_index = torch.clamp(batch.lengths - 1, max=cut)
        total = prefix_scores[rows, prefix_end_index]

        if cut + 1 < max_length:
            suffix_scores, _ = self._score_net(batch.sequences[:, cut + 1 :])
            suffix_scores = suffix_scores * batch.mask[:, cut + 1 :]
            suffix_end_index = torch.clamp(
                batch.lengths - 1 - (cut + 1), min=0, max=max_length - cut - 2
            )
            total = torch.where(
                has_suffix, suffix_scores[rows, suffix_end_index], total
            )
            total = (
                total
                + has_suffix.float()
                * prefix_scores[rows, torch.full_like(batch.lengths, cut)]
            )

        loss = F.mse_loss(total, batch.returns)
        self._score_optimizer.zero_grad()
        loss.backward()
        self._score_optimizer.step()
        return float(loss.item())

    def _ordered_differences(self, batch: _Batch) -> torch.Tensor:
        """Per-step score differences from one ordered full pass.

        The estimate at the last valid position of each episode is replaced by
        the observed return, so the final difference carries the residual
        between the fitted score and $G$.
        """
        was_training = self._score_net.training
        self._score_net.eval()
        with torch.no_grad():
            scores, _ = self._score_net(batch.sequences)
            scores = scores * batch.mask
            rows = torch.arange(len(batch.lengths), device=self._device)
            scores[rows, batch.lengths - 1] = batch.returns
            shifted = torch.cat(
                [
                    torch.zeros(len(batch.lengths), 1, device=self._device),
                    scores[:, :-1],
                ],
                dim=1,
            )
            differences = scores - shifted
        if was_training:
            self._score_net.train()
        ordered: torch.Tensor = differences
        return ordered

    def _fit_step_rewards(self, batch: _Batch, differences: torch.Tensor) -> float:
        """One optimizer step regressing the MLP on detached differences."""
        flat_mask = batch.mask.reshape(-1).cpu().numpy()
        valid_indices = np.flatnonzero(flat_mask > 0)
        sample_size = min(len(batch.lengths), len(valid_indices))
        probabilities = flat_mask[valid_indices] / flat_mask.sum()
        chosen = self._rng.choice(
            valid_indices,
            size=sample_size,
            replace=False,
            p=probabilities,
        )
        chosen_t = torch.from_numpy(np.asarray(chosen, dtype=np.int64)).to(self._device)

        targets = differences.reshape(-1)[chosen_t]
        observations = batch.observations.reshape(-1, self._obs_dim)[chosen_t]
        actions = batch.actions.reshape(-1, self._action_dim)[chosen_t]

        self._step_net.train()
        predictions = self._step_net(observations, actions).squeeze(-1)
        loss = F.mse_loss(predictions, targets)
        self._step_optimizer.zero_grad()
        loss.backward()
        self._step_optimizer.step()
        return float(loss.item())


def _soft_clamp(
    values: torch.Tensor,
    lower: Optional[torch.Tensor] = None,
    upper: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Clamp with a gradient, so the bounds stay learnable."""
    if upper is not None:
        values = upper - F.softplus(upper - values)
    if lower is not None:
        values = lower + F.softplus(values - lower)
    return values
