"""
Base abstractions for off-policy control with reward model interleaving.
"""

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from stable_baselines3.common import buffers
from stable_baselines3.common.type_aliases import ReplayBufferSamples


@dataclasses.dataclass(frozen=True)
class Trajectory:
    """A completed episode trajectory.

    Attributes:
        observations: Observations before each action, shape (T, obs_dim).
        actions: Actions taken at each step, shape (T, action_dim).
        env_rewards: Raw environment rewards (delayed aggregate or 0-imputed), shape (T,).
        terminals: Episode-end flags per step, shape (T,).
        infos: Per-step info dicts from the environment wrappers.  Contains
            at minimum ``interval_end`` (from ``ImputeMissingRewardWrapper``),
            ``delay``, ``segment``, ``segment_step`` (from
            ``DelayedRewardWrapper``).
        episode_return: Sum of env_rewards over the episode.
        next_observations: Observation returned by the step that follows each
            entry of ``observations``; on a terminal step, the terminal
            observation read before the environment resets. None for
            trajectories recorded before this field existed.
        replay_actions: Actions in the coordinates SAC's replay buffer stores,
            which is what ``RelabelingReplayBuffer`` samples. ``actions`` holds
            the values passed to ``env.step``. None for trajectories recorded
            before this field existed.
    """

    observations: np.ndarray
    actions: np.ndarray
    env_rewards: np.ndarray
    terminals: np.ndarray
    infos: Sequence[Mapping[str, Any]]
    episode_return: float
    next_observations: Optional[np.ndarray] = None
    replay_actions: Optional[np.ndarray] = None

    @property
    def fitting_actions(self) -> np.ndarray:
        """Replay actions when recorded, otherwise the environment actions."""
        return self.actions if self.replay_actions is None else self.replay_actions

    @property
    def replay_terminals(self) -> np.ndarray:
        """Terminal inputs for replay predictions; time limits still end the episode."""
        terminals = np.asarray(self.terminals, dtype=bool).copy()
        if self.infos and self.infos[-1].get("TimeLimit.truncated", False):
            terminals[-1] = False
        return terminals


class RewardModel(ABC):
    """Abstract base class for reward estimation/redistribution models.

    Attributes:
        uses_replay_actions: True when ``predict`` expects actions in the
            coordinates SAC's replay buffer samples rather than the values
            passed to ``env.step``. Models that regress rewards on actions set
            this; the callback then logs predictions on ``replay_actions``.
    """

    uses_replay_actions: bool = False

    @abstractmethod
    def predict(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Predict per-step reward estimates for a batch of transitions.

        Args:
            observations: Observations before each action, shape (T, obs_dim).
            actions: Actions taken, shape (T, action_dim).
            terminals: Episode-end flags, shape (T,). Sequence-aware models
                use this to respect episode boundaries.

        Returns:
            Per-step reward estimates, shape (T,).
        """

    @abstractmethod
    def update(
        self,
        trajectories: Sequence[Trajectory],
    ) -> Mapping[str, float]:
        """Update the model from completed episode trajectories.

        Args:
            trajectories: Completed episodes to learn from.

        Returns:
            Mapping of metric names to scalar values (e.g. buffer_size, loss).
        """

    def predict_transitions(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: Optional[np.ndarray],
        terminals: np.ndarray,
    ) -> np.ndarray:
        """Predict per-step rewards for transitions that carry successors.

        Replay passes the successor of every sampled transition. Models that
        read the successor override this method; the default ignores it and
        falls back to ``predict``.

        Args:
            observations: Observations before each action, shape (T, obs_dim).
            actions: Actions taken, shape (T, action_dim).
            next_observations: Successor observations, shape (T, obs_dim), or
                None when the caller has none.
            terminals: Episode-end flags, shape (T,).

        Returns:
            Per-step reward estimates, shape (T,).
        """
        del next_observations
        return self.predict(observations, actions, terminals)

    @property
    def obs_mask(self) -> Optional[np.ndarray]:
        """Binary observation mask applied at sample time, or None.

        When not None, RelabelingReplayBuffer multiplies sampled observations
        and next_observations element-wise by this mask, zeroing non-causal
        dimensions before they reach the policy network. Shape (obs_dim,).
        Default: None (no masking; existing models are unaffected).
        """
        return None


class RelabelingReplayBuffer(buffers.ReplayBuffer):
    """Replay buffer that relabels rewards at sample time via a reward model.

    Rewards stored in the buffer are never modified. The reward model is
    invoked on every `sample()` call so the policy always trains on
    up-to-date estimates as the model improves.
    """

    def __init__(
        self,
        *args: Any,
        reward_model: Optional[RewardModel] = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.reward_model = reward_model
        # Identity-keyed cache for the obs_mask torch tensor. The reward
        # model's obs_mask returns the same numpy array until invalidated;
        # converting it to a torch tensor on every sample() is wasted work.
        self._cached_mask_np: Optional[np.ndarray] = None
        self._cached_mask_t: Optional[torch.Tensor] = None

    def sample(
        self,
        batch_size: int,
        env: Optional[Any] = None,
    ) -> ReplayBufferSamples:
        """Sample a batch, relabeling rewards and optionally masking observations.

        Rewards are replaced by the reward model's predictions. If the reward
        model exposes a non-None obs_mask, both observations and next_observations
        are multiplied element-wise by that mask, zeroing non-causal dimensions
        before they reach the policy network.

        If no reward model is set, returns stored data unchanged.
        """
        batch = super().sample(batch_size, env)
        if self.reward_model is None:
            return batch
        new_rewards = self.reward_model.predict_transitions(
            observations=batch.observations.cpu().numpy(),
            actions=batch.actions.cpu().numpy(),
            next_observations=batch.next_observations.cpu().numpy(),
            terminals=batch.dones.cpu().numpy().squeeze(-1),
        )
        relabeled = torch.as_tensor(
            new_rewards[:, np.newaxis],
            dtype=batch.rewards.dtype,
            device=batch.rewards.device,
        )
        batch = batch._replace(rewards=relabeled)
        mask = self.reward_model.obs_mask
        if mask is not None:
            if mask is not self._cached_mask_np:
                self._cached_mask_t = torch.as_tensor(
                    mask,
                    dtype=batch.observations.dtype,
                    device=batch.observations.device,
                )
                self._cached_mask_np = mask
            mask_t = self._cached_mask_t
            batch = batch._replace(
                observations=batch.observations * mask_t,
                next_observations=batch.next_observations * mask_t,
            )
        return batch


def resolve_device(name: str) -> torch.device:
    """Resolve a device request against the hardware present when called.

    Args:
        name: ``"auto"``, ``"cpu"`` or ``"cuda"``.

    Returns:
        "auto" resolves to a CUDA device when torch reports one and to the
        CPU otherwise; "cpu" and "cuda" resolve to the named device.

    Raises:
        RuntimeError: If ``name`` is "cuda" and CUDA is unavailable.
    """
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Device {name!r} was requested but CUDA is unavailable")
    return device
