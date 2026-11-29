import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from drmdp import rewdelay


class DummyEnv(gym.Env):
    """
    Terminates on `term_steps`.
    The observation is a vector with the
    step count, with possible values {-1, 1, 2, ... term_steps}
    """

    def __init__(self, term_steps: int = 2):
        self.observation_space = spaces.Box(low=-1, high=1, shape=(3,))
        self.action_space = spaces.Discrete(3)
        self.step_count = 0
        self.term_steps = term_steps

    def step(self, action):
        del action
        self.step_count += 1
        obs = np.ones(3) * self.step_count
        reward = 1.0

        terminated = self.step_count >= self.term_steps
        truncated = False
        return obs, reward, terminated, truncated, {}

    def reset(self, seed=None, options=None):
        del seed
        del options
        self.step_count = 0
        return np.ones(3) * -1, {}


def test_delayed_reward_wrapper_with_fixed_delay_init():
    env = DummyEnv()
    wrapped = rewdelay.DelayedRewardWrapper(env, reward_delay=rewdelay.FixedDelay(2))

    assert isinstance(wrapped.reward_delay, rewdelay.FixedDelay)
    assert wrapped.reward_delay.delay == 2
    assert wrapped.observation_space == env.observation_space
    assert wrapped.action_space == env.action_space
    assert wrapped.segment is None
    assert wrapped.segment_step is None
    assert wrapped.delay is None
    assert wrapped.op(range(10)) == sum(range(10))


def test_delayed_reward_wrapper_with_fixed_delay_step():
    env = DummyEnv(term_steps=4)
    wrapped = rewdelay.DelayedRewardWrapper(env, reward_delay=rewdelay.FixedDelay(2))

    obs, info = wrapped.reset()
    np.testing.assert_array_equal(obs, np.array([-1, -1, -1]))
    assert info == {"delay": 2, "segment": 0, "segment_step": -1, "next_delay": 2}

    # Seg 1, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([1, 1, 1]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 2, "segment": 0, "segment_step": 0, "next_delay": None}

    # Ep 1, Seg 1, Step 2
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([2, 2, 2]))
    assert (reward, term, trunc) == (2.0, False, False)
    assert info == {"delay": 2, "segment": 0, "segment_step": 1, "next_delay": 2}

    # Ep 1, Seg 2, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([3, 3, 3]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 2, "segment": 1, "segment_step": 0, "next_delay": None}

    # Ep 1, Seg 2, Step 2
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([4, 4, 4]))
    assert (reward, term, trunc) == (2.0, True, False)
    assert info == {"delay": 2, "segment": 1, "segment_step": 1, "next_delay": 2}

    # Reset after termination
    obs, info = wrapped.reset()
    np.testing.assert_array_equal(obs, np.array([-1, -1, -1]))
    assert info == {"delay": 2, "segment": 0, "segment_step": -1, "next_delay": 2}

    # Ep 2, Seg 1, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([1, 1, 1]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 2, "segment": 0, "segment_step": 0, "next_delay": None}


def test_delayed_reward_wrapper_with_fixed_delay_reset():
    env = DummyEnv(term_steps=100)
    wrapped = rewdelay.DelayedRewardWrapper(env, reward_delay=rewdelay.FixedDelay(2))

    wrapped.reset()
    # Seg 1, Step 1
    wrapped.step(0)
    assert wrapped.segment == 0
    assert wrapped.segment_step == 0
    assert wrapped.rewards == [1]

    # Seg 1, Step 2
    # sement info has been reset
    # for the next step
    wrapped.step(0)
    assert wrapped.segment == 1
    assert wrapped.segment_step == -1
    assert not wrapped.rewards

    # Seg 2, Step 1
    wrapped.step(0)
    assert wrapped.segment == 1
    assert wrapped.segment_step == 0
    assert wrapped.rewards == [1]

    # Reset
    wrapped.reset()
    assert wrapped.segment == 0
    assert wrapped.segment_step == -1
    assert not wrapped.rewards


def test_delayed_reward_wrapper_with_poisson_delay_init():
    env = DummyEnv()
    wrapped = rewdelay.DelayedRewardWrapper(
        env, reward_delay=rewdelay.ClippedPoissonDelay(2, min_delay=2, max_delay=5)
    )

    assert isinstance(wrapped.reward_delay, rewdelay.ClippedPoissonDelay)
    assert wrapped.reward_delay.lam == 2
    assert wrapped.observation_space == env.observation_space
    assert wrapped.action_space == env.action_space
    assert wrapped.segment is None
    assert wrapped.segment_step is None
    assert wrapped.delay is None
    assert wrapped.op(range(10)) == sum(range(10))


def test_delayed_reward_wrapper_with_poisson_delay_step(monkeypatch):
    class MockPoissonRng:
        def __init__(self, return_value: int):
            self.return_value = return_value

        def poisson(self, lam: int):
            del lam
            return self.return_value

    env = DummyEnv(term_steps=4)
    reward_delay = rewdelay.ClippedPoissonDelay(2, min_delay=2, max_delay=5)
    wrapped = rewdelay.DelayedRewardWrapper(env, reward_delay=reward_delay)

    # Delay of 3
    monkeypatch.setattr(reward_delay, "rng", MockPoissonRng(3))

    wrapped.reset()
    # Ep 1, Seg 1, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([1, 1, 1]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 3, "segment": 0, "segment_step": 0, "next_delay": None}

    # # Ep 1, Seg 1, Step 2
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([2, 2, 2]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 3, "segment": 0, "segment_step": 1, "next_delay": None}

    # Override the sampler for the coming step
    monkeypatch.setattr(reward_delay, "rng", MockPoissonRng(2))

    # Ep 1, Seg 1, Step 3
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([3, 3, 3]))
    assert (reward, term, trunc) == (3, False, False)
    assert info == {"delay": 3, "segment": 0, "segment_step": 2, "next_delay": 2}

    # Ep 1, Seg 2, Step 1: the episode ends, so the partial window is flushed
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([4, 4, 4]))
    assert (reward, term, trunc) == (1, True, False)
    assert info == {"delay": 2, "segment": 1, "segment_step": 0, "next_delay": 2}

    # Reset after termination
    wrapped.reset()

    # Ep 2, Seg 1, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([1, 1, 1]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 2, "segment": 0, "segment_step": 0, "next_delay": None}

    # Ep 2, Seg 1, Step 2
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([2, 2, 2]))
    assert (reward, term, trunc) == (2.0, False, False)
    assert info == {"delay": 2, "segment": 0, "segment_step": 1, "next_delay": 2}

    # Ep 2, Seg 2, Step 1
    obs, reward, term, trunc, info = wrapped.step(0)
    np.testing.assert_array_equal(obs, np.array([3, 3, 3]))
    assert (reward, term, trunc) == (None, False, False)
    assert info == {"delay": 2, "segment": 1, "segment_step": 0, "next_delay": None}


def test_data_buffer():
    buffer = rewdelay.DataBuffer()
    assert buffer.max_capacity is None
    assert buffer.max_size_bytes is None
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32

    buffer.add(1)
    buffer.add(3)
    buffer.add(5)
    buffer.add(7)
    assert buffer.buffer == [1, 1, 3, 5, 7]
    assert buffer.size() == 5
    assert buffer.size_bytes() == 64

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


def test_data_buffer_max_capacity_with_latest_acc_mode():
    buffer = rewdelay.DataBuffer(
        max_capacity=10,
    )

    for value in range(100):
        buffer.add(value)
        assert buffer.size() <= 10
        # latest
        assert buffer.buffer == list(range(max(0, value - 10 + 1), value + 1))

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


def test_data_buffer_max_capacity_with_first_acc_mode():
    buffer = rewdelay.DataBuffer(max_capacity=10, acc_mode="FIRST")

    for value in range(100):
        buffer.add(value)
        assert buffer.size() <= 10
        # first
        assert buffer.buffer == list(range(0, min(value + 1, 10)))

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


def test_data_buffer_max_size_bytes_with_latest_acc_mode():
    buffer = rewdelay.DataBuffer(max_size_bytes=128)

    for value in range(100):
        buffer.add(value)
        assert buffer.size() > 0
        assert buffer.size_bytes() <= 128
        # latest
        assert buffer.buffer[-1] == value

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


def test_data_buffer_max_size_bytes_with_first_acc_mode():
    buffer = rewdelay.DataBuffer(max_size_bytes=128, acc_mode="FIRST")

    for value in range(100):
        buffer.add(value)
        assert buffer.size() > 0
        assert buffer.size_bytes() <= 128
        # latest
        assert buffer.buffer[0] == 0

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


class TestFixedDelayMethods:
    def test_range_returns_delay_pair(self):
        delay = rewdelay.FixedDelay(5)
        assert delay.range() == (5, 5)

    def test_id_returns_fixed(self):
        assert rewdelay.FixedDelay.id() == "fixed"


class TestUniformDelayMethods:
    def test_range_returns_min_max(self):
        delay = rewdelay.UniformDelay(2, 6)
        assert delay.range() == (2, 6)

    def test_id_returns_uniform(self):
        assert rewdelay.UniformDelay.id() == "uniform"

    def test_sample_within_range(self):
        delay = rewdelay.UniformDelay(3, 7)
        for _ in range(20):
            sample = delay.sample()
            assert 3 <= sample <= 7


class TestClippedPoissonDelayMethods:
    def test_range_uses_provided_bounds(self):
        delay = rewdelay.ClippedPoissonDelay(5, min_delay=2, max_delay=10)
        assert delay.range() == (2, 10)

    def test_id_returns_clipped_poisson(self):
        assert rewdelay.ClippedPoissonDelay.id() == "clipped-poisson"

    def test_sample_within_clipped_range(self):
        delay = rewdelay.ClippedPoissonDelay(3, min_delay=1, max_delay=5)
        for _ in range(20):
            sample = delay.sample()
            assert 1 <= int(sample) <= 5


class TestWindowedTaskSchedule:
    def test_fixed_mode_next_update_ep(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="fixed", init_update_ep=10)
        assert schedule.next_update_ep == 20  # curr(10) + init(10)

    def test_double_mode_next_update_ep(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="double", init_update_ep=5)
        assert schedule.next_update_ep == 10  # curr(5) * 2

    def test_invalid_mode_raises_value_error(self):
        with pytest.raises(ValueError):
            rewdelay.WindowedTaskSchedule(mode="invalid", init_update_ep=10)

    def test_step_advances_at_boundary_fixed(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="fixed", init_update_ep=10)
        schedule.step(20)
        assert schedule.curr_update_ep == 20
        assert schedule.next_update_ep == 30

    def test_step_advances_at_boundary_double(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="double", init_update_ep=5)
        schedule.step(10)  # next_update_ep was 10
        assert schedule.curr_update_ep == 10
        assert schedule.next_update_ep == 20  # 10 * 2

    def test_step_no_change_before_boundary(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="fixed", init_update_ep=10)
        schedule.step(5)
        assert schedule.curr_update_ep == 10
        assert schedule.next_update_ep == 20

    def test_set_state_and_current_window_done(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="fixed", init_update_ep=10)
        assert not schedule.current_window_done
        schedule.set_state(True)
        assert schedule.current_window_done
        schedule.set_state(False)
        assert not schedule.current_window_done

    def test_step_resets_done_state(self):
        schedule = rewdelay.WindowedTaskSchedule(mode="double", init_update_ep=5)
        schedule.set_state(True)
        assert schedule.current_window_done
        schedule.step(10)  # triggers boundary advancement
        assert not schedule.current_window_done


class TestSupportsName:
    def test_get_name_contains_class_name(self):
        env = DummyEnv()
        wrapped = rewdelay.DelayedRewardWrapper(
            env, reward_delay=rewdelay.FixedDelay(2)
        )
        wrapped.reset()
        name = wrapped.get_name()
        assert "DelayedRewardWrapper" in name

    def test_get_env_name_contains_underlying_class(self):
        env = DummyEnv()
        wrapped = rewdelay.DelayedRewardWrapper(
            env, reward_delay=rewdelay.FixedDelay(2)
        )
        wrapped.reset()
        env_name = wrapped.get_env_name()
        assert "DummyEnv" in env_name


def test_data_buffer_max_capacity_max_size_bytes_with_latest_acc_mode():
    buffer = rewdelay.DataBuffer(
        max_capacity=2,
        max_size_bytes=128,
    )

    for value in range(100):
        buffer.add(value)
        assert 0 < buffer.size() <= 2
        assert buffer.size_bytes() <= 128
        # latest
        assert buffer.buffer[-1] == value

    buffer.clear()
    assert buffer.size() == 0
    assert buffer.size_bytes() == 0

    buffer.add(1)
    assert buffer.buffer == [1]
    assert buffer.size() == 1
    assert buffer.size_bytes() == 32


# ---------------------------------------------------------------------------
# TestImputeMissingRewardWrapper
# ---------------------------------------------------------------------------


class TestImputeMissingRewardWrapper:
    """Tests for ImputeMissingRewardWrapper.

    Focuses on the info["interval_end"] flag introduced to let downstream
    components identify interval boundaries without relying on reward != 0.
    """

    def _make_env(self, delay: int = 3) -> rewdelay.ImputeMissingRewardWrapper:
        """Build a DelayedRewardWrapper + ImputeMissingRewardWrapper stack."""
        env = DummyEnv(term_steps=100)
        env = rewdelay.DelayedRewardWrapper(
            env, reward_delay=rewdelay.FixedDelay(delay)
        )
        return rewdelay.ImputeMissingRewardWrapper(env, impute_value=0.0)

    def test_interval_end_false_on_non_boundary_step(self):
        """info["interval_end"] is False on steps where no reward is emitted."""
        env = self._make_env(delay=3)
        env.reset()
        _, _, _, _, info = env.step(0)
        assert info["interval_end"] is False

    def test_interval_end_true_on_boundary_step(self):
        """info["interval_end"] is True on the final step of a signal interval."""
        env = self._make_env(delay=3)
        env.reset()
        # Steps 1 and 2 are non-boundary; step 3 (index 2) ends the interval.
        env.step(0)
        env.step(0)
        _, _, _, _, info = env.step(0)
        assert info["interval_end"] is True

    def test_interval_end_true_when_aggregate_reward_is_zero(self):
        """interval_end is True even when the aggregate reward sums to 0.

        This is the key case that motivated using info["interval_end"] instead
        of checking reward != 0: per-step rewards that cancel out would produce
        a non-zero interval_end flag but a zero imputed reward.
        """

        class ZeroRewardEnv(gym.Env):
            """All per-step rewards are 0.0."""

            def __init__(self) -> None:
                self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(2,))
                self.action_space = spaces.Discrete(2)

            def step(self, action):
                del action
                return np.zeros(2), 0.0, False, False, {}

            def reset(self, seed=None, options=None):
                del seed, options
                return np.zeros(2), {}

        env: gym.Env = ZeroRewardEnv()
        env = rewdelay.DelayedRewardWrapper(env, reward_delay=rewdelay.FixedDelay(2))
        env = rewdelay.ImputeMissingRewardWrapper(env, impute_value=0.0)
        env.reset()
        env.step(0)
        _, reward, _, _, info = env.step(0)
        # Aggregate reward is 0.0 + 0.0 = 0.0, but interval_end must be True.
        assert reward == 0.0
        assert info["interval_end"] is True

    def test_non_boundary_reward_is_imputed_to_zero(self):
        """Non-boundary steps return the configured impute_value (0.0)."""
        env = self._make_env(delay=3)
        env.reset()
        _, reward, _, _, info = env.step(0)
        assert reward == 0.0
        assert info["interval_end"] is False

    def test_boundary_reward_passes_through(self):
        """The aggregate reward on a boundary step is not altered."""
        env = self._make_env(delay=3)
        env.reset()
        env.step(0)
        env.step(0)
        _, reward, _, _, info = env.step(0)
        # DummyEnv always returns 1.0; aggregate over 3 steps = 3.0.
        assert reward == 3.0
        assert info["interval_end"] is True


# ---------------------------------------------------------------------------
# TestDelayedRewardWrapperEpisodeEnd
# ---------------------------------------------------------------------------


class TestDelayedRewardWrapperEpisodeEnd:
    """Tests for window flushing at termination and truncation."""

    def test_terminated_episode_flushes_partial_window(self):
        """A terminal step inside a window emits the rewards collected so far."""
        env = DummyEnv(term_steps=3)
        wrapped = rewdelay.DelayedRewardWrapper(
            env, reward_delay=rewdelay.FixedDelay(2)
        )
        wrapped.reset()

        _, reward, term, _, _ = wrapped.step(0)
        assert (reward, term) == (None, False)

        _, reward, term, _, _ = wrapped.step(0)
        assert (reward, term) == (2.0, False)

        _, reward, term, _, info = wrapped.step(0)
        assert (reward, term) == (1.0, True)
        assert info["segment_step"] == 0
        assert info["delay"] == 2

    def test_truncated_episode_flushes_partial_window(self):
        """A truncated step inside a window also emits the collected rewards."""

        class TruncatingEnv(DummyEnv):
            """DummyEnv that truncates instead of terminating."""

            def step(self, action):
                obs, reward, term, _, info = super().step(action)
                return obs, reward, False, term, info

        wrapped = rewdelay.DelayedRewardWrapper(
            TruncatingEnv(term_steps=3), reward_delay=rewdelay.FixedDelay(2)
        )
        wrapped.reset()
        wrapped.step(0)
        wrapped.step(0)

        _, reward, term, trunc, _ = wrapped.step(0)
        assert (reward, term, trunc) == (1.0, False, True)

    @pytest.mark.parametrize("term_steps,delay", [(4, 2), (5, 2), (7, 3), (1, 4)])
    def test_emitted_rewards_sum_to_episode_return(self, term_steps, delay):
        """Every per-step reward is emitted exactly once over the episode."""
        env = DummyEnv(term_steps=term_steps)
        wrapped = rewdelay.DelayedRewardWrapper(
            env, reward_delay=rewdelay.FixedDelay(delay)
        )
        wrapped.reset()

        emitted = []
        for _ in range(term_steps):
            _, reward, term, trunc, _ = wrapped.step(0)
            if reward is not None:
                emitted.append(reward)
            if term or trunc:
                break

        assert sum(emitted) == pytest.approx(float(term_steps))
