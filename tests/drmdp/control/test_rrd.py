"""
Tests for drmdp.control.rrd: RRDRewardModel, _RNetwork, _Episode.
"""

from typing import List, Sequence

import numpy as np
import pytest
import torch

from drmdp.control import base, rrd


class TestRNetwork:
    def test_successor_enters_as_state_difference(self):
        """The third input block is s - s_next, matching the reference input."""
        torch.manual_seed(0)
        net = rrd._RNetwork(obs_dim=2, action_dim=1, hidden_dim=4, num_hidden_layers=1)
        # Keep only the difference block of the first layer so the output is
        # a linear read-out of (s - s_next).
        with torch.no_grad():
            net._layers[0].weight.zero_()
            net._layers[0].weight[:, 3:5] = 1.0
            net._layers[0].bias.zero_()
            net._final.weight.fill_(1.0 / 4.0)
        observations = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
        next_observations = torch.tensor([[0.0, 0.0], [0.0, 0.0]])

        preds = net(observations, torch.zeros(2, 1), next_observations)

        np.testing.assert_allclose(
            preds.detach().squeeze(-1).numpy(), [3.0, 0.0], rtol=1e-6
        )


class TestRRDRewardModelPredict:
    @pytest.fixture()
    def model(self) -> rrd.RRDRewardModel:
        return rrd.RRDRewardModel(obs_dim=2, action_dim=1, hidden_dim=8, seed=0)

    def test_predict_transitions_shape(self, model):
        """predict_transitions returns one value per transition."""
        obs = np.zeros((6, 2), dtype=np.float32)
        actions = np.zeros((6, 1), dtype=np.float32)
        next_obs = np.ones((6, 2), dtype=np.float32)
        terminals = np.zeros(6, dtype=np.float32)

        rewards = model.predict_transitions(obs, actions, next_obs, terminals)

        assert rewards.shape == (6,)
        assert rewards.dtype == np.float32

    def test_predict_transitions_requires_successors(self, model):
        """A batch without successors raises instead of reading zeros."""
        obs = np.zeros((3, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="successor observations are required"):
            model.predict_transitions(
                observations=obs,
                actions=np.zeros((3, 1), dtype=np.float32),
                next_observations=None,
                terminals=np.zeros(3, dtype=np.float32),
            )

    def test_predict_raises(self, model):
        """predict cannot answer without successors, so it raises."""
        with pytest.raises(ValueError, match="predict_transitions is required"):
            model.predict(
                observations=np.zeros((3, 2), dtype=np.float32),
                actions=np.zeros((3, 1), dtype=np.float32),
                terminals=np.zeros(3, dtype=np.float32),
            )

    def test_predictions_follow_batch_order(self, model):
        """Reordering the batch reorders the predictions."""
        rng = np.random.default_rng(1)
        obs = rng.normal(size=(5, 2)).astype(np.float32)
        actions = rng.normal(size=(5, 1)).astype(np.float32)
        next_obs = rng.normal(size=(5, 2)).astype(np.float32)
        terminals = np.zeros(5, dtype=np.float32)

        forward = model.predict_transitions(obs, actions, next_obs, terminals)
        backward = model.predict_transitions(
            obs[::-1], actions[::-1], next_obs[::-1], terminals[::-1]
        )

        np.testing.assert_allclose(backward, forward[::-1], rtol=1e-6)

    def test_uses_replay_actions(self, model):
        """Replay supplies buffer-space actions, so fitting reads the same."""
        assert model.uses_replay_actions is True


class TestRRDRewardModelSampling:
    def test_subset_covers_episode_when_k_equals_t(self):
        """K = T draws every index exactly once."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, subset_size=8, seed=0)
        indices = model._sample_indices(8)
        assert sorted(indices.tolist()) == list(range(8))

    def test_subset_is_distinct_when_k_below_t(self):
        """K < T draws distinct indices."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, subset_size=4, seed=0)
        indices = model._sample_indices(10)
        assert len(indices) == 4
        assert len(set(indices.tolist())) == 4

    def test_subset_repeats_when_episode_shorter_than_k(self):
        """T < K draws with replacement and still returns K indices."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, subset_size=16, seed=0)
        indices = model._sample_indices(3)
        assert len(indices) == 16
        assert set(indices.tolist()) <= {0, 1, 2}

    def test_episodes_drawn_in_proportion_to_length(self):
        """A ten-step episode is drawn about ten times as often as a one-step one."""
        model = rrd.RRDRewardModel(
            obs_dim=2,
            action_dim=1,
            subset_size=2,
            episodes_per_step=1,
            seed=0,
        )
        long_episode = _make_trajectory(length=10, episode_return=1.0, fill=1.0)
        short_episode = _make_trajectory(length=1, episode_return=1.0, fill=2.0)
        model.update([long_episode, short_episode])

        counts = {1.0: 0, 2.0: 0}
        for _ in range(300):
            observations, _, _, _ = model._sample_batch()
            counts[float(observations[0, 0, 0])] += 1

        assert counts[1.0] > 5 * counts[2.0]


class TestRRDRewardModelUpdate:
    def test_update_returns_float_metrics(self):
        """Every metric is a float and the pool counts the episode."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, hidden_dim=8, seed=0)
        metrics = model.update([_make_trajectory(length=4, episode_return=4.0)])

        assert isinstance(metrics, dict)
        for value in metrics.values():
            assert isinstance(value, float)
        assert metrics["pool_episodes"] == 1.0
        assert metrics["pool_steps"] == 4.0

    def test_empty_update_returns_zeros(self):
        """No trajectories produce a zero-filled metric mapping."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, seed=0)
        metrics = model.update([])
        assert set(metrics.values()) == {0.0}

    def test_missing_successors_raise(self):
        """A trajectory without successors cannot be fit."""
        model = rrd.RRDRewardModel(obs_dim=2, action_dim=1, seed=0)
        trajectory = _make_trajectory(length=4, episode_return=4.0)
        legacy = base.Trajectory(
            observations=trajectory.observations,
            actions=trajectory.actions,
            env_rewards=trajectory.env_rewards,
            terminals=trajectory.terminals,
            infos=trajectory.infos,
            episode_return=trajectory.episode_return,
        )
        with pytest.raises(ValueError, match="successor observations"):
            model.update([legacy])

    def test_pool_evicts_oldest_episode(self):
        """The transition budget drops the oldest episode first."""
        model = rrd.RRDRewardModel(
            obs_dim=2, action_dim=1, hidden_dim=4, max_pool_steps=10, seed=0
        )
        for episode_return in (1.0, 2.0, 3.0):
            model.update([_make_trajectory(length=6, episode_return=episode_return)])

        assert len(model._pool) == 1
        assert model._pool[0].episode_return == pytest.approx(3.0)

    def test_subset_mean_reaches_episode_mean(self):
        """Repeated fits move the subset mean onto G/T."""
        model = rrd.RRDRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=8,
            learning_rate=1e-2,
            subset_size=4,
            episodes_per_step=1,
            training_steps=1,
            seed=0,
        )
        trajectory = _make_trajectory(length=8, episode_return=16.0)

        for _ in range(300):
            model.update([_make_trajectory(length=8, episode_return=16.0)])

        obs = trajectory.observations
        preds = model.predict_transitions(
            obs,
            trajectory.actions,
            trajectory.next_observations,
            trajectory.terminals,
        )
        assert float(preds.mean()) == pytest.approx(2.0, abs=0.2)


class TestRRDRewardModelPlantedReward:
    def test_held_out_return_error_decreases(self):
        """Fitting on episodes with a planted reward lowers error on unseen episodes."""
        train = _planted_episodes(num_episodes=16, length=20, seed=0)
        held_out = _planted_episodes(num_episodes=8, length=20, seed=1)
        torch.manual_seed(0)
        model = rrd.RRDRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=32,
            learning_rate=1e-3,
            subset_size=8,
            episodes_per_step=8,
            training_steps=50,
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
            model = rrd.RRDRewardModel(
                obs_dim=2,
                action_dim=1,
                hidden_dim=32,
                learning_rate=1e-3,
                subset_size=8,
                episodes_per_step=8,
                training_steps=50,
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


def _make_trajectory(
    length: int, episode_return: float, fill: float = 1.0
) -> base.Trajectory:
    """Build a constant trajectory whose rewards sum to episode_return."""
    observations = np.full((length, 2), fill, dtype=np.float32)
    next_observations = np.zeros((length, 2), dtype=np.float32)
    env_rewards = np.zeros(length, dtype=np.float32)
    env_rewards[-1] = episode_return
    return base.Trajectory(
        observations=observations,
        actions=np.zeros((length, 1), dtype=np.float32),
        env_rewards=env_rewards,
        terminals=np.array([False] * (length - 1) + [True]),
        infos=tuple(
            {"interval_end": step_idx == length - 1} for step_idx in range(length)
        ),
        episode_return=episode_return,
        next_observations=next_observations,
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
