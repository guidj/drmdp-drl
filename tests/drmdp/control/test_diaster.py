"""
Tests for drmdp.control.diaster: DiasterRewardModel, _SubTrajectoryScore,
_StepRewardNetwork, _soft_clamp.
"""

import typing
from typing import List, Sequence

import numpy as np
import pytest
import torch

from drmdp.control import base, diaster


class TestSoftClamp:
    def test_values_pulled_inside_learnable_bounds(self):
        """A large value lands just under the upper bound, a small one above the lower."""
        lower = torch.tensor(-10.0)
        upper = torch.tensor(0.5)

        high = diaster._soft_clamp(torch.tensor([100.0]), lower, upper)
        low = diaster._soft_clamp(torch.tensor([-100.0]), lower, upper)

        assert float(high) == pytest.approx(0.5, abs=1e-4)
        assert float(low) == pytest.approx(-10.0, abs=1e-4)


class TestSubTrajectoryScore:
    def test_returns_one_score_per_step(self):
        """The head emits a scalar per timestep plus the final hidden state."""
        net = diaster._SubTrajectoryScore(input_dim=3, hidden_dim=4)
        scores, hidden = net(torch.zeros(2, 5, 3))

        assert scores.shape == (2, 5)
        assert hidden.shape == (1, 2, 4)

    def test_fresh_hidden_state_differs_from_continued_one(self):
        """Passing no hidden state resets the GRU, as the two episode sides require."""
        torch.manual_seed(0)
        net = diaster._SubTrajectoryScore(input_dim=3, hidden_dim=4)
        prefix = torch.ones(1, 2, 3)
        suffix = torch.full((1, 3, 3), 2.0)

        torch.manual_seed(1)
        _, carried = net(prefix)
        torch.manual_seed(1)
        fresh, _ = net(suffix)
        torch.manual_seed(1)
        continued, _ = net(suffix, carried)

        assert not torch.allclose(fresh, continued)


class TestDiasterRewardModelPredict:
    def test_predict_shape_and_dtype(self):
        """Predictions are one float32 value per step."""
        model = diaster.DiasterRewardModel(obs_dim=2, action_dim=1, seed=0)
        preds = model.predict(
            np.zeros((4, 2), dtype=np.float32),
            np.zeros((4, 1), dtype=np.float32),
            np.zeros(4, dtype=np.float32),
        )

        assert preds.shape == (4,)
        assert preds.dtype == np.float32

    def test_predict_is_deterministic(self):
        """Replay sampling must not inherit the score network's noise."""
        model = diaster.DiasterRewardModel(obs_dim=2, action_dim=1, seed=0)
        obs = np.random.default_rng(0).normal(size=(6, 2)).astype(np.float32)
        actions = np.zeros((6, 1), dtype=np.float32)
        terminals = np.zeros(6, dtype=np.float32)

        first = model.predict(obs, actions, terminals)
        second = model.predict(obs, actions, terminals)

        np.testing.assert_array_equal(first, second)

    def test_predict_is_markovian(self):
        """Repeated (state, action) pairs get the same prediction at any position."""
        model = diaster.DiasterRewardModel(obs_dim=2, action_dim=1, seed=0)
        obs = np.zeros((3, 2), dtype=np.float32)
        actions = np.zeros((3, 1), dtype=np.float32)
        preds = model.predict(obs, actions, np.zeros(3, dtype=np.float32))

        np.testing.assert_allclose(preds, preds[0])

    def test_uses_replay_actions(self):
        """Replay supplies buffer-space actions, so fitting reads the same."""
        model = diaster.DiasterRewardModel(obs_dim=2, action_dim=1, seed=0)
        assert model.uses_replay_actions is True


class TestOrderedDifferences:
    def test_terminal_anchor_replaces_last_prefix_estimate(self):
        """The last difference is G minus the estimate at the previous position."""
        model = _model_with_scores([[1.0, 2.0, 4.0, 7.0]])
        batch = _make_batch(lengths=[4], returns=[10.0])

        differences = model._ordered_differences(batch)

        np.testing.assert_allclose(
            differences.numpy(), [[1.0, 1.0, 2.0, 6.0]], rtol=1e-6
        )

    def test_first_difference_starts_from_zero(self):
        """$U(\\tau_{:0}) = 0$, so the first step's credit is its own score."""
        model = _model_with_scores([[3.0, 5.0]])
        batch = _make_batch(lengths=[2], returns=[5.0])

        differences = model._ordered_differences(batch)

        np.testing.assert_allclose(differences.numpy(), [[3.0, 2.0]], rtol=1e-6)

    def test_one_step_episode_gets_the_return(self):
        """T = 1 leaves the anchored return as the only difference."""
        model = _model_with_scores([[4.0]])
        batch = _make_batch(lengths=[1], returns=[7.0])

        differences = model._ordered_differences(batch)

        np.testing.assert_allclose(differences.numpy(), [[7.0]], rtol=1e-6)

    def test_padding_is_masked_per_episode(self):
        """Shorter episodes keep their own anchor; padding does not bleed in."""
        model = _model_with_scores([[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]])
        batch = _make_batch(lengths=[3, 2], returns=[9.0, 5.0])

        differences = model._ordered_differences(batch)

        np.testing.assert_allclose(
            differences.numpy()[:2, :2], [[1.0, 1.0], [1.0, 4.0]], rtol=1e-6
        )

    def test_differences_are_detached(self):
        """The MLP must not back-propagate into the score network."""
        model = _model_with_scores([[1.0, 2.0, 4.0]])
        batch = _make_batch(lengths=[3], returns=[4.0])

        differences = model._ordered_differences(batch)

        assert differences.requires_grad is False


class TestFitScores:
    def test_one_cut_identity_sums_both_sides(self):
        """The target is U(prefix) + U(suffix) with the sides encoded apart."""
        model = _model_with_scores([[2.0, 2.0, 2.0, 2.0]])
        model._rng = _FixedCutGenerator(1)
        batch = _make_batch(lengths=[4], returns=[10.0])

        assert model._fit_scores(batch) == pytest.approx(36.0, abs=1e-4)

    def test_cut_at_last_position_scores_the_whole_episode(self):
        """An empty suffix reduces the target to U of the full episode."""
        model = _model_with_scores([[2.0, 2.0, 2.0, 2.0]])
        model._rng = _FixedCutGenerator(3)
        batch = _make_batch(lengths=[4], returns=[10.0])

        assert model._fit_scores(batch) == pytest.approx(64.0, abs=1e-4)

    def test_short_episode_needs_no_suffix(self):
        """An episode ending before the cut contributes only its own score."""
        model = _model_with_scores([[2.0, 2.0, 2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
        model._rng = _FixedCutGenerator(2)
        batch = _make_batch(lengths=[4, 2], returns=[10.0, 5.0])

        expected = ((4.0 - 10.0) ** 2 + (2.0 - 5.0) ** 2) / 2.0
        assert model._fit_scores(batch) == pytest.approx(expected, abs=1e-4)


class TestFitStepRewards:
    def test_samples_valid_steps_only(self):
        """Padding positions never reach the step-reward MLP."""
        model = _model_with_scores([[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]])
        recorder = _RecordingStepNet()
        model._step_net = recorder
        model._step_optimizer = torch.optim.Adam(recorder.parameters(), lr=1e-3)
        batch = _make_batch(lengths=[3, 1], returns=[9.0, 5.0])
        differences = model._ordered_differences(batch)

        model._fit_step_rewards(batch, differences)

        assert recorder.observations is not None
        assert torch.all(recorder.observations == 1.0)


class TestDiasterRewardModelUpdate:
    def test_update_returns_float_metrics(self):
        """Every metric is a float and the buffer counts the episodes."""
        model = _small_model()
        metrics = model.update([_make_trajectory(length=4, episode_return=4.0)])

        assert isinstance(metrics, dict)
        for value in metrics.values():
            assert isinstance(value, float)
        assert metrics["buffer_size"] == 1.0
        assert metrics["training_steps"] == float(
            model._subtraj_score_steps + model._step_updates
        )
        assert np.isfinite(metrics["score_loss"])
        assert np.isfinite(metrics["step_loss"])

    def test_empty_update_returns_zeros(self):
        """No trajectories produce a zero-filled metric mapping."""
        model = _small_model()
        assert set(model.update([]).values()) == {0.0}

    def test_buffer_evicts_oldest_episode(self):
        """The episode budget drops the oldest episode first."""
        model = diaster.DiasterRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=4,
            step_hidden_dim=4,
            subtraj_score_steps=1,
            step_updates=1,
            max_buffer_size=2,
            seed=0,
        )
        for episode_return in (1.0, 2.0, 3.0):
            model.update([_make_trajectory(length=3, episode_return=episode_return)])

        assert len(model._buffer) == 2
        assert model._buffer[-1].episode_return == pytest.approx(3.0)

    def test_predict_is_finite_after_update(self):
        """A fit leaves the MLP answering with finite values."""
        model = _small_model()
        for _ in range(3):
            model.update([_make_trajectory(length=5, episode_return=5.0)])

        preds = model.predict(
            np.zeros((5, 2), dtype=np.float32),
            np.zeros((5, 1), dtype=np.float32),
            np.zeros(5, dtype=np.float32),
        )

        assert np.all(np.isfinite(preds))


class TestDiasterRewardModelPlantedReward:
    def test_held_out_return_error_decreases(self):
        """Fitting on episodes with a planted reward lowers error on unseen episodes."""
        train = _planted_episodes(num_episodes=16, length=20, seed=0)
        held_out = _planted_episodes(num_episodes=8, length=20, seed=1)
        torch.manual_seed(0)
        model = diaster.DiasterRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=32,
            step_hidden_dim=32,
            learning_rate=1e-3,
            subtraj_score_steps=20,
            step_updates=20,
            episodes_per_batch=16,
            seed=0,
        )
        before = _squared_return_error(model, held_out)

        for _ in range(10):
            model.update(train)

        assert _squared_return_error(model, held_out) < 0.25 * before

    def test_same_seed_reproduces_predictions(self):
        """Two models built and fitted under one seed predict identically."""
        train = _planted_episodes(num_episodes=8, length=10, seed=0)
        predictions = []
        for _ in range(2):
            torch.manual_seed(0)
            model = diaster.DiasterRewardModel(
                obs_dim=2,
                action_dim=1,
                hidden_dim=32,
                step_hidden_dim=32,
                learning_rate=1e-3,
                subtraj_score_steps=20,
                step_updates=20,
                episodes_per_batch=16,
                seed=0,
            )
            model.update(train)
            assert train[0].replay_actions is not None
            predictions.append(
                model.predict_transitions(
                    train[0].observations,
                    train[0].replay_actions,
                    train[0].next_observations,
                    train[0].terminals,
                )
            )

        np.testing.assert_allclose(predictions[0], predictions[1], atol=1e-6)


class _FixedScoreNet(torch.nn.Module):
    """Returns prescribed scores for every batch row."""

    def __init__(self, scores) -> None:
        super().__init__()
        self._scores = torch.as_tensor(scores, dtype=torch.float32)
        self._scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, inputs, hidden=None):
        rows = inputs.shape[0]
        steps = inputs.shape[1]
        scores = self._scores[:, :steps]
        return scores.expand(rows, -1).clone() * self._scale, hidden


class _FixedCutGenerator:
    """Returns a prescribed cut point from ``integers``."""

    def __init__(self, cut: int) -> None:
        self._cut = cut

    def integers(self, low, high, size=None):
        del high
        assert low == 0
        if size is None:
            return int(self._cut)
        return np.full(size, self._cut, dtype=np.int64)


class _RecordingStepNet(torch.nn.Module):
    """Captures the observations it was called with."""

    def __init__(self) -> None:
        super().__init__()
        self.observations = None
        self._offset = torch.nn.Parameter(torch.zeros(1))

    def forward(self, observations, actions):
        del actions
        self.observations = observations.detach().clone()
        return (observations.sum(dim=-1, keepdim=True) + self._offset) * 0.0


def _model_with_scores(scores) -> diaster.DiasterRewardModel:
    """Build a model whose score network is replaced by fixed outputs."""
    model = diaster.DiasterRewardModel(obs_dim=2, action_dim=1, seed=0)
    model._score_net = typing.cast(diaster._SubTrajectoryScore, _FixedScoreNet(scores))
    return model


def _small_model() -> diaster.DiasterRewardModel:
    """Model small enough for fast tests."""
    return diaster.DiasterRewardModel(
        obs_dim=2,
        action_dim=1,
        hidden_dim=4,
        step_hidden_dim=4,
        subtraj_score_steps=2,
        step_updates=2,
        seed=0,
    )


def _make_batch(lengths, returns) -> diaster._Batch:
    """Build a padded batch whose real observations are 1.0 and padding is 0.0."""
    rows = len(lengths)
    max_length = max(lengths)
    observations = np.zeros((rows, max_length, 2), dtype=np.float32)
    actions = np.zeros((rows, max_length, 1), dtype=np.float32)
    mask = np.zeros((rows, max_length), dtype=np.float32)
    for row, length in enumerate(lengths):
        observations[row, :length] = 1.0
        mask[row, :length] = 1.0
    sequences = np.concatenate([observations, actions], axis=-1)
    return diaster._Batch(
        sequences=torch.from_numpy(sequences),
        observations=torch.from_numpy(observations),
        actions=torch.from_numpy(actions),
        mask=torch.from_numpy(mask),
        lengths=torch.tensor(lengths, dtype=torch.int64),
        returns=torch.tensor(returns, dtype=torch.float32),
    )


def _make_trajectory(length: int, episode_return: float) -> base.Trajectory:
    """Build a constant trajectory whose rewards sum to episode_return."""
    env_rewards = np.zeros(length, dtype=np.float32)
    env_rewards[-1] = episode_return
    return base.Trajectory(
        observations=np.ones((length, 2), dtype=np.float32),
        actions=np.zeros((length, 1), dtype=np.float32),
        env_rewards=env_rewards,
        terminals=np.array([False] * (length - 1) + [True]),
        infos=tuple(
            {"interval_end": step_idx == length - 1} for step_idx in range(length)
        ),
        episode_return=episode_return,
        next_observations=np.zeros((length, 2), dtype=np.float32),
        replay_actions=np.zeros((length, 1), dtype=np.float32),
    )


def _planted_episodes(
    num_episodes: int, length: int, seed: int
) -> List[base.Trajectory]:
    """Episodes whose reward is 1 exactly when the first observation exceeds 0.5."""
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(num_episodes):
        observations = rng.uniform(0, 1, (length, 2)).astype(np.float32)
        next_observations = rng.uniform(0, 1, (length, 2)).astype(np.float32)
        rewards = (observations[:, 0] > 0.5).astype(np.float32)
        episodes.append(
            base.Trajectory(
                observations=observations,
                actions=np.zeros((length, 1), dtype=np.float32),
                env_rewards=rewards,
                terminals=np.array([False] * (length - 1) + [True]),
                infos=tuple(
                    {"interval_end": step_idx == length - 1}
                    for step_idx in range(length)
                ),
                episode_return=float(rewards.sum()),
                next_observations=next_observations,
                replay_actions=np.zeros((length, 1), dtype=np.float32),
            )
        )
    return episodes


def _squared_return_error(
    model: base.RewardModel, episodes: Sequence[base.Trajectory]
) -> float:
    """Mean squared gap between each episode's predicted reward sum and its return."""
    gaps = []
    for episode in episodes:
        assert episode.replay_actions is not None
        predicted = model.predict_transitions(
            episode.observations,
            episode.replay_actions,
            episode.next_observations,
            episode.terminals,
        )
        gaps.append((float(predicted.sum()) - episode.episode_return) ** 2)
    return float(np.mean(gaps))
