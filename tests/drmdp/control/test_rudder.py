"""
Tests for drmdp.control.rudder: RUDDERRewardModel, _ReturnLSTM,
RUDDERReplayBuffer, _EpisodeRecord.
"""

import unittest.mock
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np
import pytest
import torch

from drmdp.control import base, rudder


class TestReturnLSTM:
    def test_predicts_from_every_prefix(self):
        """The head emits one return prediction per prefix."""
        net = rudder._ReturnLSTM(input_dim=3, hidden_dim=4)
        predictions, cell = net(torch.zeros(2, 5, 3))

        assert predictions.shape == (2, 5)
        assert cell.shape == (2, 4)

    def test_cell_integrates_without_forgetting(self):
        """With no forget gate, continuing from a cell equals one longer pass."""
        torch.manual_seed(0)
        net = rudder._ReturnLSTM(input_dim=3, hidden_dim=4)
        inputs = torch.randn(1, 6, 3)

        full, _ = net(inputs)
        _, cell = net(inputs[:, :2])
        continued, _ = net(inputs[:, 2:], cell)

        torch.testing.assert_close(continued, full[:, 2:])


class TestEpisodeCredits:
    def test_credits_conserve_an_imperfect_predictor(self):
        """Anchoring the last step makes the credits sum to G for any weights."""
        model = _make_model()

        credits = model.episode_credits(
            observations=np.zeros((6, 2), dtype=np.float32),
            actions=np.zeros((6, 1), dtype=np.float32),
            episode_return=4.25,
        )

        assert float(credits.sum()) == pytest.approx(4.25, abs=1e-5)

    def test_only_the_last_credit_carries_the_residual(self):
        """Open-episode differences keep their values; the last one absorbs G - p_T."""
        model = _make_model()
        observations = np.arange(8, dtype=np.float32).reshape(4, 2)
        actions = np.zeros((4, 1), dtype=np.float32)

        open_credits = model.episode_credits(observations, actions)
        closed_credits = model.episode_credits(
            observations, actions, episode_return=3.0
        )

        np.testing.assert_allclose(closed_credits[:-1], open_credits[:-1], rtol=1e-6)
        residual = 3.0 - float(open_credits.sum())
        assert float(closed_credits[-1] - open_credits[-1]) == pytest.approx(
            residual, abs=1e-5
        )

    def test_open_episode_credits_sum_to_the_prefix_prediction(self):
        """Without G the credits telescope to p_T."""
        model = _make_model()
        observations = np.zeros((3, 2), dtype=np.float32)
        actions = np.zeros((3, 1), dtype=np.float32)

        predictions = model._prefix_predictions(observations, actions)
        credits = model.episode_credits(observations, actions)

        assert float(credits.sum()) == pytest.approx(float(predictions[-1]), abs=1e-5)

    def test_one_step_episode_gets_the_return(self):
        """T = 1 has no earlier step to compare with, so the credit is G."""
        model = _make_model()
        credits = model.episode_credits(
            observations=np.zeros((1, 2), dtype=np.float32),
            actions=np.zeros((1, 1), dtype=np.float32),
            episode_return=2.5,
        )

        np.testing.assert_allclose(credits, [2.5], rtol=1e-6)

    def test_empty_episode_returns_empty_credits(self):
        """An empty prefix has no steps to credit."""
        model = _make_model()
        credits = model.episode_credits(
            observations=np.zeros((0, 2), dtype=np.float32),
            actions=np.zeros((0, 1), dtype=np.float32),
        )

        assert credits.shape == (0,)

    def test_history_changes_credit_at_the_same_state_action(self):
        """Two episodes ending in one (state, action) get different credits."""
        model = _make_model()
        final_obs = np.full((1, 2), 0.5, dtype=np.float32)
        final_action = np.full((1, 1), 0.5, dtype=np.float32)
        long_history = np.ones((5, 2), dtype=np.float32)
        short_history = np.ones((2, 2), dtype=np.float32)

        long_credits = model.episode_credits(
            np.concatenate([long_history, final_obs]),
            np.concatenate([np.zeros((5, 1), dtype=np.float32), final_action]),
        )
        short_credits = model.episode_credits(
            np.concatenate([short_history, final_obs]),
            np.concatenate([np.zeros((2, 1), dtype=np.float32), final_action]),
        )

        assert abs(float(long_credits[-1] - short_credits[-1])) > 1e-6

    def test_predict_raises(self):
        """A shuffled batch of transitions has no episode order to use."""
        model = _make_model()
        with pytest.raises(ValueError, match="episode_credits is required"):
            model.predict(
                observations=np.zeros((3, 2), dtype=np.float32),
                actions=np.zeros((3, 1), dtype=np.float32),
                terminals=np.zeros(3, dtype=np.float32),
            )


class TestRUDDERRewardModelUpdate:
    def test_update_returns_float_metrics_and_marks_fitted(self):
        """The first fit flips is_fitted and bumps the weights version."""
        model = _make_model()
        assert model.is_fitted is False

        metrics = model.update([_make_episode(length=4, episode_return=4.0)])

        assert all(isinstance(value, float) for value in metrics.values())
        assert metrics["buffer_size"] == 1.0
        assert model.is_fitted is True
        assert model.version == 1

    def test_return_scale_keeps_credits_in_return_units(self):
        """A scaled fit still returns credits that sum to the episode return."""
        model = rudder.RUDDERRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=8,
            learning_rate=1e-2,
            training_steps=5,
            return_scale=100.0,
            seed=0,
        )
        episode = _make_episode(length=6, episode_return=-700.0)
        for _ in range(10):
            model.update([episode])

        credits = model.episode_credits(
            episode.observations, episode.actions, episode_return=-700.0
        )

        assert float(credits.sum()) == pytest.approx(-700.0, abs=1e-3)
        predicted = float(
            model._prefix_predictions(episode.observations, episode.actions)[-1]
        )
        assert abs(predicted + 700.0) < 600.0

    def test_empty_update_returns_zeros(self):
        """No trajectories produce a zero-filled metric mapping."""
        model = _make_model()
        assert set(model.update([]).values()) == {0.0}
        assert model.is_fitted is False

    def test_terminal_error_decreases(self):
        """Repeated fits on one return move the terminal prediction onto it."""
        model = rudder.RUDDERRewardModel(
            obs_dim=2,
            action_dim=1,
            hidden_dim=8,
            learning_rate=1e-2,
            training_steps=20,
            seed=0,
        )
        episode = _make_episode(length=6, episode_return=7.0)
        observations = episode.observations
        actions = episode.actions

        initial = abs(float(model._prefix_predictions(observations, actions)[-1]) - 7.0)
        for _ in range(20):
            model.update([episode])
        final = abs(float(model._prefix_predictions(observations, actions)[-1]) - 7.0)

        assert final < initial


class TestRUDDERReplayBuffer:
    def test_rejects_multiple_environments(self):
        """One corpus cannot serve a vectorized environment."""
        with pytest.raises(ValueError, match="requires one environment"):
            _make_buffer(n_envs=2)

    def test_records_episode_and_offset_per_transition(self):
        """Each stored transition maps to an episode and its position inside it."""
        buffer = _make_buffer(buffer_size=16)
        _fill_episode(buffer, length=3)
        _add_step(buffer, reward=1.0, done=True)
        _fill_episode(buffer, length=2)

        np.testing.assert_array_equal(buffer._episode_ids[:5], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(buffer._offsets[:5], [0, 1, 2, 3, 0])

    def test_cold_start_keeps_stored_rewards(self):
        """Before the first fit every sampled transition keeps its stored reward."""
        model = _make_model()
        buffer = _make_buffer(reward_model=model)
        _fill_episode(buffer, length=3)
        _add_step(buffer, reward=2.0, done=True)

        batch = buffer._get_samples(np.array([0, 3]))

        np.testing.assert_allclose(
            batch.rewards.numpy().reshape(-1), [0.0, 2.0], rtol=1e-6
        )
        assert buffer.relabel_stats == {"credited": 0.0, "fallback": 2.0}

    def test_fitted_model_relabels_from_episode_credits(self):
        """After a fit the sampled reward is the credit at the transition's offset."""
        model = _make_model()
        buffer = _make_buffer(reward_model=model)
        _fill_episode(buffer, length=3)
        _add_step(buffer, reward=5.0, done=True)
        model.update([_make_episode(length=4, episode_return=5.0)])

        batch = buffer._get_samples(np.array([1]))

        record = buffer._corpus[0]
        expected = model.episode_credits(
            observations=np.stack(record.observations),
            actions=np.stack(record.actions),
            episode_return=record.episode_return,
        )
        assert float(batch.rewards.numpy().reshape(-1)[0]) == pytest.approx(
            float(expected[1]), abs=1e-6
        )
        assert buffer.relabel_stats["credited"] == 1.0

    def test_credits_change_after_an_update(self):
        """A new weights version invalidates cached credits."""
        model = _make_model()
        buffer = _make_buffer(reward_model=model)
        _fill_episode(buffer, length=3)
        _add_step(buffer, reward=5.0, done=True)
        model.update([_make_episode(length=4, episode_return=5.0)])
        first = buffer._credits_for(np.array([0, 1, 2, 3])).copy()

        for _ in range(5):
            model.update([_make_episode(length=4, episode_return=5.0)])
        second = buffer._credits_for(np.array([0, 1, 2, 3]))

        assert not np.allclose(first, second)

    def test_closed_episode_is_rebuilt_once_per_weights_version(self):
        """Batches that sample different offsets of a closed episode share one rebuild."""
        model = _make_model()
        buffer = _make_buffer(reward_model=model)
        _fill_episode(buffer, length=3)
        _add_step(buffer, reward=5.0, done=True)
        _fill_episode(buffer, length=2)
        model.update([_make_episode(length=4, episode_return=5.0)])
        with unittest.mock.patch.object(
            model, "episode_credits", wraps=model.episode_credits
        ) as rebuild:
            for offsets in ([0], [2], [1, 3], [3]):
                buffer._credits_for(np.array(offsets))

        assert rebuild.call_count == 1
        assert len(rebuild.call_args.kwargs["observations"]) == 4

    def test_closed_episode_is_anchored_on_its_reward_sum(self):
        """The corpus stores G as the sum of the rewards the policy received."""
        buffer = _make_buffer(reward_model=_make_model())
        _fill_episode(buffer, length=2)
        _add_step(buffer, reward=1.5, done=True)
        _add_step(buffer, reward=2.5, done=True, truncated=True)

        assert buffer._corpus[0].episode_return == pytest.approx(1.5)
        assert buffer._corpus[1].episode_return == pytest.approx(2.5)

    def test_wrapped_buffer_keeps_every_resident_transition_resolvable(self):
        """Overwriting old transitions drops their corpus entries, never the live ones."""
        model = _make_model()
        buffer = _make_buffer(buffer_size=6, reward_model=model)
        for _ in range(4):
            _fill_episode(buffer, length=3)
            _add_step(buffer, reward=1.0, done=True)
        model.update([_make_episode(length=4, episode_return=1.0)])

        credits = buffer._credits_for(np.arange(buffer.size()))

        assert credits.shape == (6,)
        assert np.all(np.isfinite(credits))

    def test_missing_record_raises(self):
        """A sampled episode with no corpus entry is a configuration error."""
        model = _make_model()
        buffer = _make_buffer(reward_model=model)
        _fill_episode(buffer, length=2)
        _add_step(buffer, reward=1.0, done=True)
        model.update([_make_episode(length=3, episode_return=1.0)])
        buffer._corpus.clear()

        with pytest.raises(RuntimeError, match="no episode record"):
            buffer._credits_for(np.array([0]))


def _make_model() -> rudder.RUDDERRewardModel:
    """Model small enough for fast tests, with a fixed initialization."""
    torch.manual_seed(0)
    return rudder.RUDDERRewardModel(
        obs_dim=2, action_dim=1, hidden_dim=4, learning_rate=1e-2, seed=0
    )


def _make_episode(length: int, episode_return: float) -> base.Trajectory:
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


def _make_buffer(
    buffer_size: int = 64,
    reward_model: Optional[rudder.RUDDERRewardModel] = None,
    n_envs: int = 1,
) -> rudder.RUDDERReplayBuffer:
    """Build a buffer over a two-dimensional observation and one action."""
    return rudder.RUDDERReplayBuffer(
        buffer_size=buffer_size,
        observation_space=gym.spaces.Box(-np.inf, np.inf, shape=(2,)),
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(1,)),
        device="cpu",
        n_envs=n_envs,
        reward_model=reward_model,
    )


def _add_step(
    buffer: rudder.RUDDERReplayBuffer,
    reward: float,
    done: bool,
    truncated: bool = False,
) -> None:
    """Append one transition."""
    observation = np.zeros((1, 2), dtype=np.float32)
    info: Dict[str, Any] = {"interval_end": True}
    if done and truncated:
        info["TimeLimit.truncated"] = True
    buffer.add(
        obs=observation,
        next_obs=observation.copy(),
        action=np.zeros((1, 1), dtype=np.float32),
        reward=np.array([reward], dtype=np.float32),
        done=np.array([done]),
        infos=[info],
    )


def _fill_episode(buffer: rudder.RUDDERReplayBuffer, length: int) -> None:
    """Append length-1 continuing steps; the caller closes the episode."""
    for _ in range(length):
        _add_step(buffer, reward=0.0, done=False)
