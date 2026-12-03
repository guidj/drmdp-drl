"""
RUDDER: return decomposition by differences of return predictions.

An LSTM reads the (state, action) pairs of an episode in order and predicts
the episode return from each prefix. Write $p_j$ for the prediction after
reading $j$ pairs, with $p_0 = 0$. The redistributed reward of step $t$ is the
difference

    r_t = p_{t+1} - p_t

so the credits of a whole episode sum to $p_T$. Anchoring the last step on the
observed return $G$ replaces that step's credit by

    r_{T-1} = (p_T - p_{T-1}) + (G - p_T) = G - p_{T-1}

and the episode's credits then sum to $G$ exactly, for any predictor.

The weights are fitted on finished episodes only, because the target $G$
exists only once the episode closes. A fitted model assigns credits to the
steps of an episode that is still running, from the prefix recorded so far;
the last recorded step's credit changes when the episode closes and the
residual lands.

Replay needs each transition's position inside its episode, which a shuffled
batch of transitions does not carry. `RUDDERReplayBuffer` keeps an episode
corpus beside the standard buffer and rebuilds only the prefixes the sampled
transitions need.
"""

import dataclasses
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common import buffers
from stable_baselines3.common.type_aliases import ReplayBufferSamples

from drmdp.control import base


class _ReturnLSTM(nn.Module):
    """Integrating LSTM predicting the episode return from each prefix.

    Follows the reference tutorial (widmi/rudder-a-practical-tutorial) and the
    authors' demonstration (``rudder-demo/rudder.py``, Appendix S4.2.1): no
    forget gate and no output gate, the cell input sees only the current pair,
    the input gate sees only the previous output, and the output is the cell
    state itself. The cell therefore sums gated per-step contributions, which
    is what makes prediction differences a per-step credit.

    Args:
        input_dim: Observation plus action dimension.
        hidden_dim: Number of cells.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self._cell_input = nn.Linear(input_dim, hidden_dim)
        self._input_gate = nn.Linear(hidden_dim, hidden_dim)
        self._head = nn.Linear(hidden_dim, 1)
        nn.init.xavier_normal_(self._cell_input.weight)
        nn.init.xavier_normal_(self._input_gate.weight)
        nn.init.zeros_(self._cell_input.bias)
        nn.init.zeros_(self._input_gate.bias)

    def forward(
        self,
        inputs: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict the return from every prefix of the input sequence.

        Args:
            inputs: Shape (B, T, input_dim).
            cell: Cell state of shape (B, hidden_dim) to continue from, or None.

        Returns:
            Predictions of shape (B, T), entry $j-1$ being $p_j$, and the
            final cell state.
        """
        cell_inputs = torch.tanh(self._cell_input(inputs))
        if cell is None:
            cell = inputs.new_zeros(inputs.shape[0], cell_inputs.shape[-1])
        outputs: List[torch.Tensor] = []
        for step in range(inputs.shape[1]):
            gate = torch.sigmoid(self._input_gate(cell))
            cell = cell + gate * cell_inputs[:, step]
            outputs.append(cell)
        hidden = torch.stack(outputs, dim=1)
        return self._head(hidden).squeeze(-1), cell


class RUDDERRewardModel(base.RewardModel):
    """Return-prediction reward model, fitted on finished episodes.

    Attributes:
        uses_replay_actions: True. Replay supplies buffer-space actions and
            the LSTM is fitted on the same values.
        aux_weight: Weight of the prefix loss applied to every earlier
            prediction of the same episode return; 0.5 as in the reference
            (``continuous_pred_factor``).
        training_steps: Optimizer steps per ``update`` call.
        return_scale: Divisor applied to $G$ before fitting. Predictions and
            credits are multiplied back, so they stay in return units.
        version: Incremented by every ``update`` call, so prefix credits can
            be cached against the weights that produced them.
        is_fitted: False until the first ``update``; replay uses stored
            rewards until then.
    """

    uses_replay_actions = True

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        aux_weight: float = 0.5,
        training_steps: int = 1,
        max_buffer_size: int = 200,
        return_scale: float = 1.0,
        seed: Optional[int] = None,
        device: str = "auto",
    ) -> None:
        self._obs_dim = obs_dim
        self._action_dim = action_dim
        self._device = base.resolve_device(device)
        self._net = _ReturnLSTM(obs_dim + action_dim, hidden_dim).to(self._device)
        self._optimizer = torch.optim.Adam(
            self._net.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self._aux_weight = aux_weight
        self._training_steps = training_steps
        self._max_buffer_size = max_buffer_size
        self._return_scale = return_scale
        self._rng = np.random.default_rng(seed)
        self._episodes: List[_Episode] = []
        self._version = 0
        self.is_fitted = False

    @property
    def version(self) -> int:
        """Weights version, bumped after each fit."""
        return self._version

    def predict(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Raise: a shuffled batch carries no episode order.

        Credits are differences of prefix predictions, which need the ordered
        pairs of an episode. ``episode_credits`` supplies them, and
        ``RUDDERReplayBuffer`` calls it with the prefixes it recorded.

        Args:
            observations: Unused.
            actions: Unused.
            terminals: Unused.

        Raises:
            ValueError: Always.
        """
        del observations, actions, terminals
        raise ValueError(
            "RUDDERRewardModel redistributes rewards over ordered episodes; "
            "episode_credits is required"
        )

    def episode_credits(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        episode_return: Optional[float] = None,
    ) -> np.ndarray:
        """Redistribute one episode's reward over its steps.

        Args:
            observations: Shape (T, obs_dim), in episode order.
            actions: Shape (T, action_dim), in episode order.
            episode_return: $G$ when the episode has finished, else None. With
                $G$, the last credit is $G - p_{T-1}$, so the credits sum to
                $G$; without it, every credit is a difference of predictions.

        Returns:
            Per-step credits, shape (T,), dtype float32.
        """
        if len(observations) == 0:
            return np.zeros(0, dtype=np.float32)
        predictions = self._prefix_predictions(observations, actions)
        credits = np.diff(predictions)
        if episode_return is not None:
            credits[-1] = episode_return - predictions[-2]
        return credits.astype(np.float32)

    def update(
        self,
        trajectories: Sequence[base.Trajectory],
    ) -> Mapping[str, float]:
        """Fit the return predictor on completed episodes.

        Args:
            trajectories: Finished episodes, each carrying its return.

        Returns:
            Metrics: buffer_size, training_steps, return_loss (the terminal
            loss of the last optimizer step), aux_loss.
        """
        self._episodes.extend(
            _Episode(
                observations=trajectory.observations,
                actions=trajectory.fitting_actions,
                episode_return=trajectory.episode_return,
            )
            for trajectory in trajectories
        )
        if len(self._episodes) > self._max_buffer_size:
            self._episodes = self._episodes[-self._max_buffer_size :]

        if not self._episodes:
            return {
                "buffer_size": 0.0,
                "training_steps": 0.0,
                "return_loss": 0.0,
                "aux_loss": 0.0,
            }

        return_loss = 0.0
        aux_loss = 0.0
        for _ in range(self._training_steps):
            sequences, mask, returns = self._sample_batch()
            predictions, _ = self._net(sequences)
            lengths = mask.sum(dim=1).long()
            rows = torch.arange(len(lengths), device=self._device)
            terminal = predictions[rows, lengths - 1]
            return_loss_t = F.mse_loss(terminal, returns)
            squared = (predictions - returns.unsqueeze(1)) ** 2 * mask
            prefix_scores = squared.sum() / mask.sum()
            loss = return_loss_t + self._aux_weight * prefix_scores
            self._optimizer.zero_grad()
            loss.backward()
            self._optimizer.step()
            return_loss = float(return_loss_t.item())
            aux_loss = float(prefix_scores.item())

        self._version += 1
        self.is_fitted = True
        return {
            "buffer_size": float(len(self._episodes)),
            "training_steps": float(self._training_steps),
            "return_loss": return_loss,
            "aux_loss": aux_loss,
        }

    def _sample_batch(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw episodes and pad their (state, action) sequences to one length."""
        episode_indices = self._rng.permutation(len(self._episodes))
        episodes = [self._episodes[idx] for idx in episode_indices]
        lengths = np.array([len(episode.observations) for episode in episodes])
        max_length = int(lengths.max())
        sequences = np.zeros(
            (len(episodes), max_length, self._obs_dim + self._action_dim),
            dtype=np.float32,
        )
        mask = np.zeros((len(episodes), max_length), dtype=np.float32)
        returns = np.array(
            [episode.episode_return / self._return_scale for episode in episodes]
        )
        for row, episode in enumerate(episodes):
            length = len(episode.observations)
            sequences[row, :length] = np.concatenate(
                [episode.observations, episode.actions], axis=-1
            )
            mask[row, :length] = 1.0
        return (
            torch.from_numpy(sequences).to(self._device),
            torch.from_numpy(mask).to(self._device),
            torch.from_numpy(returns.astype(np.float32)).to(self._device),
        )

    def _prefix_predictions(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
    ) -> np.ndarray:
        """Return $p_0, \\ldots, p_T$ for one episode, as float64."""
        sequences = np.concatenate([observations, actions], axis=-1)
        was_training = self._net.training
        self._net.eval()
        with torch.no_grad():
            predictions, _ = self._net(
                torch.from_numpy(np.ascontiguousarray(sequences, dtype=np.float32))
                .unsqueeze(0)
                .to(self._device)
            )
        if was_training:
            self._net.train()
        scaled: np.ndarray = (
            np.concatenate(
                [[0.0], predictions.squeeze(0).cpu().numpy().astype(np.float64)]
            )
            * self._return_scale
        )
        return scaled


@dataclasses.dataclass
class _Episode:
    """One episode retained for fitting.

    Attributes:
        observations: Shape (T, obs_dim).
        actions: Shape (T, action_dim).
        episode_return: $G$, the sum of the rewards the policy received.
    """

    observations: np.ndarray
    actions: np.ndarray
    episode_return: float


@dataclasses.dataclass
class _EpisodeRecord:
    """Ordered transitions of one episode, keyed by the buffer's episode id.

    Attributes:
        episode_id: Identifier assigned when the episode's first step arrives.
        observations: List of per-step observations, in episode order.
        actions: List of per-step actions, in episode order.
        reward_sum: Sum of the rewards the policy received so far.
        start_step: First global step of the episode.
        episode_return: $G$ once the episode closes, else None.
    """

    episode_id: int
    observations: List[np.ndarray] = dataclasses.field(default_factory=list)
    actions: List[np.ndarray] = dataclasses.field(default_factory=list)
    reward_sum: float = 0.0
    start_step: int = 0
    episode_return: Optional[float] = None

    @property
    def length(self) -> int:
        """Number of transitions recorded so far."""
        return len(self.observations)


class RUDDERReplayBuffer(buffers.ReplayBuffer):
    """Replay buffer carrying each transition's position inside its episode.

    Transitions are stored by the parent class. Beside them, an episode corpus
    keeps the ordered pairs of every episode still resident in the buffer, so
    a sampled transition can be given its prefix.

    Credits are rebuilt per episode from the recorded prefix and cached by
    episode, weights version and prefix length. A prefix is recomputed when
    the weights change or the episode grows; the cached credits of a closed
    episode never change again.

    Args:
        *args: Forwarded to ``ReplayBuffer``.
        reward_model: The ``RUDDERRewardModel`` that assigns credits.
        **kwargs: Forwarded to ``ReplayBuffer``.
    """

    def __init__(
        self,
        *args: Any,
        reward_model: Optional[RUDDERRewardModel] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if self.n_envs != 1:
            raise ValueError(
                "RUDDERReplayBuffer keeps one episode corpus and requires one environment"
            )
        self.reward_model = reward_model
        self._episode_ids = np.full(self.buffer_size, -1, dtype=np.int64)
        self._offsets = np.full(self.buffer_size, -1, dtype=np.int64)
        self._corpus: Dict[int, _EpisodeRecord] = {}
        self._current_episode_id = 0
        self._current_record = _EpisodeRecord(episode_id=0, start_step=0)
        self._total_steps = 0
        self._credit_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._fallback_count = 0
        self._credit_count = 0

    @property
    def relabel_stats(self) -> Mapping[str, float]:
        """Transitions relabelled from credits, and transitions left on stored rewards."""
        return {
            "credited": float(self._credit_count),
            "fallback": float(self._fallback_count),
        }

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: List[Dict[str, Any]],
    ) -> None:
        """Store a transition and append it to the episode corpus."""
        handle = self.pos
        super().add(obs, next_obs, action, reward, done, infos)

        record = self._current_record
        self._episode_ids[handle] = record.episode_id
        self._offsets[handle] = record.length
        record.observations.append(np.asarray(obs[0], dtype=np.float32).copy())
        record.actions.append(np.asarray(action[0], dtype=np.float32).copy())
        record.reward_sum += float(np.asarray(reward).reshape(-1)[0])
        self._total_steps += 1

        if bool(np.asarray(done).reshape(-1)[0]):
            record.episode_return = record.reward_sum
            self._corpus[record.episode_id] = record
            for key in [
                key for key in self._credit_cache if key[0] == record.episode_id
            ]:
                del self._credit_cache[key]
            self._drop_stale_episodes()
            self._current_episode_id += 1
            self._current_record = _EpisodeRecord(
                episode_id=self._current_episode_id,
                start_step=self._total_steps,
            )

    def sample(
        self,
        batch_size: int,
        env: Optional[Any] = None,
    ) -> ReplayBufferSamples:
        """Sample transitions, replacing their rewards with episode credits."""
        batch_inds = np.random.randint(0, self.size(), size=batch_size)
        return self._get_samples(batch_inds, env=env)

    def _get_samples(
        self,
        batch_inds: np.ndarray,
        env: Optional[Any] = None,
    ) -> ReplayBufferSamples:
        """Build a batch, relabelling rewards from the episode corpus."""
        batch = super()._get_samples(batch_inds, env=env)
        if self.reward_model is None or not self.reward_model.is_fitted:
            self._fallback_count += len(batch_inds)
            return batch

        credits = self._credits_for(batch_inds)
        return batch._replace(
            rewards=torch.as_tensor(
                credits[:, np.newaxis],
                dtype=batch.rewards.dtype,
                device=batch.rewards.device,
            )
        )

    def _credits_for(self, batch_inds: np.ndarray) -> np.ndarray:
        """Credits for every sampled transition."""
        credits = np.empty(len(batch_inds), dtype=np.float32)
        by_episode: Dict[int, List[int]] = {}
        for row, handle in enumerate(batch_inds):
            episode_id = int(self._episode_ids[handle])
            by_episode.setdefault(episode_id, []).append(row)

        for episode_id, rows in by_episode.items():
            episode_credits = self._episode_credits(
                episode_id, max(int(self._offsets[batch_inds[row]]) for row in rows) + 1
            )
            for row in rows:
                credits[row] = episode_credits[int(self._offsets[batch_inds[row]])]
        self._credit_count += len(batch_inds)
        return credits

    def _episode_credits(self, episode_id: int, prefix_length: int) -> np.ndarray:
        """Credits of one episode's recorded prefix, cached by weights version."""
        assert self.reward_model is not None
        record = self._corpus.get(episode_id)
        if record is None:
            record = (
                self._current_record if episode_id == self._current_episode_id else None
            )
        if record is None:
            raise RuntimeError(
                f"no episode record for sampled episode {episode_id}; "
                "the corpus is smaller than the replay buffer"
            )
        # A closed episode is rebuilt once per weights version at full length:
        # the LSTM is causal, so credits before the last step do not depend on
        # how much of the episode the batch asked for.
        if record is not self._current_record or prefix_length > record.length:
            prefix_length = record.length
        # The residual belongs to the episode's last step, so it applies only
        # when the rebuilt prefix reaches it.
        episode_return = (
            record.episode_return if prefix_length == record.length else None
        )
        key = (episode_id, self.reward_model.version, prefix_length)
        cached = self._credit_cache.get(key)
        if cached is None:
            cached = self.reward_model.episode_credits(
                observations=np.stack(record.observations[:prefix_length]),
                actions=np.stack(record.actions[:prefix_length]),
                episode_return=episode_return,
            )
            self._credit_cache[key] = cached
        return cached

    def _drop_stale_episodes(self) -> None:
        """Drop episodes whose last transition the ring buffer has overwritten."""
        oldest_resident_step = self._total_steps - self.size()
        for episode_id in sorted(self._corpus):
            record = self._corpus[episode_id]
            if record.start_step + record.length > oldest_resident_step:
                break
            del self._corpus[episode_id]
            for key in [key for key in self._credit_cache if key[0] == episode_id]:
                del self._credit_cache[key]
