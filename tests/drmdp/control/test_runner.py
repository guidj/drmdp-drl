"""
Tests for drmdp.control.runner: TrainingArgs, RewardModelUpdateCallback,
_RewardObsLoggingCallback, StepEvalCallback, run(), run_batch(),
_make_reward_model, parse_single_cli, _generate_configs, _load_configs,
and parse_reward_model_kwargs.
"""

import dataclasses
import json
import os
import pathlib
import tempfile
import unittest.mock
from typing import Any, Dict, List, Mapping, Optional, Sequence

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common import buffers

from drmdp.control import base, dgra, diaster, ircr, rrd, rudder, runner


class TestRewardModelUpdateCallback:
    def test_trajectory_built_correctly_across_episode(self):
        """Completed Trajectory has correct observations, actions, episode_return."""
        model = _TrackingRewardModel()
        callback = _build_callback(reward_model=model, update_every=1000)
        sac = _make_mock_sac(obs_dim=3)

        rng = np.random.default_rng(0)
        obs_seq = [rng.uniform(size=3).astype(np.float32) for _ in range(4)]
        actions = [rng.uniform(size=1).astype(np.float32) for _ in range(4)]
        rewards = [1.0, 2.0, 3.0, 4.0]

        for step_idx in range(4):
            done = step_idx == 3
            _step_callback(
                callback,
                sac,
                obs_before=obs_seq[step_idx],
                action=actions[step_idx],
                reward=rewards[step_idx],
                done=done,
                num_timesteps=step_idx + 1,
            )

        assert len(callback._pending_trajectories) == 1
        traj = callback._pending_trajectories[0]
        np.testing.assert_allclose(traj.observations, np.stack(obs_seq), atol=1e-6)
        np.testing.assert_allclose(traj.actions, np.stack(actions), atol=1e-6)
        assert traj.episode_return == pytest.approx(sum(rewards))

    def test_update_called_at_configured_interval(self):
        """reward_model.update() is called when num_timesteps is a multiple of update_every."""
        model = _TrackingRewardModel()
        update_every = 5
        callback = _build_callback(reward_model=model, update_every=update_every)
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 6):
            done = step_idx == 3
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert model.update_calls == 1

    def test_update_not_called_before_interval(self):
        """No update fires if num_timesteps has not reached the interval yet."""
        model = _TrackingRewardModel()
        callback = _build_callback(reward_model=model, update_every=100)
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 5):
            done = step_idx == 2
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert model.update_calls == 0

    def test_update_fires_when_episode_completes_after_modulo_boundary(self):
        """Update fires at the step an episode completes, even if that step
        is not an exact multiple of update_every_n_steps."""
        model = _TrackingRewardModel()
        update_every = 5
        callback = _build_callback(reward_model=model, update_every=update_every)
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 8):
            done = step_idx == 6
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert model.update_calls == 1

    def test_clear_buffer_on_update(self):
        """replay_buffer.reset() is called after the reward model update when flag is set."""
        model = _TrackingRewardModel()
        callback = _build_callback(
            reward_model=model, update_every=3, clear_buffer=True
        )
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 4):
            done = step_idx == 2
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert sac.replay_buffer.reset_count == 1

    def test_clear_buffer_not_called_when_flag_off(self):
        """replay_buffer.reset() is NOT called when clear_buffer_on_update=False."""
        model = _TrackingRewardModel()
        callback = _build_callback(
            reward_model=model, update_every=3, clear_buffer=False
        )
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 4):
            done = step_idx == 2
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert sac.replay_buffer.reset_count == 0

    def test_logger_called_at_log_frequency(self):
        """ExperimentLogger.log() fires every log_episode_frequency episodes.

        4 episodes with log_episode_frequency=2: logs at episodes 2 and 4
        only; episodes 1 and 3 must be skipped by the modulo gate.
        """
        train_logger = _MockLogger()
        callback = _build_callback(log_episode_freq=2, train_logger=train_logger)
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        timestep = 0
        for _ in range(4):
            for step_idx in range(3):
                timestep += 1
                done = step_idx == 2
                _step_callback(callback, sac, obs, action, 1.0, done, timestep)

        logged_episodes = [call["episode"] for call in train_logger.log_calls]
        assert logged_episodes == [2, 4]
        assert all(
            call["info"]["training_complete"] is False
            for call in train_logger.log_calls
        )

    def test_training_end_logs_final_unlogged_episode(self):
        """_on_training_end() emits a final log for an episode skipped by the gate."""
        train_logger = _MockLogger()
        callback = _build_callback(log_episode_freq=2, train_logger=train_logger)
        callback._on_training_start()
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        timestep = 0
        for _ in range(3):
            for step_idx in range(3):
                timestep += 1
                done = step_idx == 2
                _step_callback(callback, sac, obs, action, 1.0, done, timestep)

        logged_during = [call["episode"] for call in train_logger.log_calls]
        assert logged_during == [2]

        callback._on_training_end()

        logged_total = [call["episode"] for call in train_logger.log_calls]
        assert logged_total == [2, 3]
        final_call = train_logger.log_calls[-1]
        assert final_call["info"]["training_complete"] is True
        assert final_call["steps"] == 3

    def test_training_end_no_duplicate_log_when_last_episode_already_logged(self):
        """_on_training_end() must not re-log if the final episode already passed the gate."""
        train_logger = _MockLogger()
        callback = _build_callback(log_episode_freq=1, train_logger=train_logger)
        callback._on_training_start()
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 4):
            done = step_idx == 3
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert len(train_logger.log_calls) == 1
        callback._on_training_end()
        assert len(train_logger.log_calls) == 1

    def test_training_end_flushes_pending_trajectories(self):
        """_on_training_end() passes remaining pending trajectories to the model."""
        model = _TrackingRewardModel()
        callback = _build_callback(reward_model=model, update_every=1000)
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 4):
            done = step_idx == 2
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert model.update_calls == 0

        callback._on_training_end()

        assert model.update_calls == 1

    def test_update_seconds_logged(self):
        """Wall time of reward_model.update reaches the episode log's metrics."""
        model = _TrackingRewardModel()
        train_logger = _MockLogger()
        callback = _build_callback(
            reward_model=model,
            update_every=2,
            log_episode_freq=1,
            train_logger=train_logger,
        )
        callback._on_training_start()
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 5):
            done = step_idx % 2 == 0
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert model.update_calls == 2
        metrics = [
            call["info"]["reward_model"]
            for call in train_logger.log_calls
            if "reward_model" in call["info"]
        ]
        assert metrics[-1]["update_seconds"] >= 0.0
        assert metrics[-1]["buffer_size"] == 1.0

        """elapsed_seconds is present and non-negative in each logged info dict."""
        train_logger = _MockLogger()
        callback = _build_callback(log_episode_freq=1, train_logger=train_logger)
        callback._on_training_start()
        sac = _make_mock_sac()
        obs = np.zeros(3, dtype=np.float32)
        action = np.zeros(1, dtype=np.float32)

        for step_idx in range(1, 4):
            done = step_idx == 3
            _step_callback(callback, sac, obs, action, 1.0, done, step_idx)

        assert len(train_logger.log_calls) == 1
        assert "elapsed_seconds" in train_logger.log_calls[0]["info"]
        assert train_logger.log_calls[0]["info"]["elapsed_seconds"] >= 0.0


class TestRewardModelUpdateCallbackTransitions:
    def test_successors_and_buffer_actions_recorded_per_episode(self):
        """Terminal steps record the terminal observation, not the reset state."""
        model = _TrackingRewardModel()
        callback = _build_callback(reward_model=model, update_every=1000)
        sac = _make_mock_sac(obs_dim=2)
        steps = [
            # (obs_before, new_obs, terminal_obs, env action, buffer action, done)
            ([0.0, 0.0], [1.0, 1.0], None, 2.0, 1.0, False),
            ([1.0, 1.0], [9.0, 9.0], [2.0, 2.0], 4.0, 2.0, True),
        ]
        for step_idx, (before, after, terminal, env_act, buf_act, done) in enumerate(
            steps, start=1
        ):
            sac._last_obs = np.array([before], dtype=np.float32)
            callback.model = sac
            info = {"terminal_observation": np.array(terminal)} if terminal else {}
            callback.locals = {
                "actions": np.array([[env_act]], dtype=np.float32),
                "buffer_actions": np.array([[buf_act]], dtype=np.float32),
                "new_obs": np.array([after], dtype=np.float32),
                "rewards": np.array([1.0]),
                "dones": np.array([done]),
                "infos": [info],
            }
            callback.num_timesteps = step_idx
            callback._on_step()

        trajectory = callback._pending_trajectories[0]
        np.testing.assert_allclose(
            trajectory.next_observations, [[1.0, 1.0], [2.0, 2.0]]
        )
        np.testing.assert_allclose(trajectory.actions, [[2.0], [4.0]])
        np.testing.assert_allclose(trajectory.replay_actions, [[1.0], [2.0]])


class TestRun:
    @pytest.fixture()
    def output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    def test_run_completes_without_error(self, output_dir):
        """run() exits without raising for a short Pendulum-v1 experiment."""
        args = self._base_args(output_dir)
        runner.run(args)

    def test_output_files_created(self, output_dir):
        """After run(), experiment-logs.jsonl and experiment-params.json exist."""
        args = self._base_args(output_dir)
        runner.run(args)

        assert os.path.isfile(os.path.join(output_dir, "experiment-logs.jsonl"))
        assert os.path.isfile(os.path.join(output_dir, "experiment-params.json"))

    def test_sac_model_saved(self, output_dir):
        """After run(), the SAC model checkpoint file exists."""
        args = self._base_args(output_dir)
        runner.run(args)

        assert os.path.isfile(os.path.join(output_dir, "sac_model.zip"))

    def test_clear_buffer_on_update_does_not_crash(self, output_dir):
        """run() with clear_buffer_on_update=True completes without error."""
        args = dataclasses.replace(
            self._base_args(output_dir), clear_buffer_on_update=True
        )
        runner.run(args)

    def test_hc_run_completes_without_error(self, output_dir):
        """run() with agent_type='hc' exits without raising."""
        args = dataclasses.replace(
            self._base_args(output_dir), agent_type="hc", num_steps=200
        )
        runner.run(args)

    def test_hc_model_saved(self, output_dir):
        """After an HC run, hc_model.zip exists in output_dir."""
        args = dataclasses.replace(
            self._base_args(output_dir), agent_type="hc", num_steps=200
        )
        runner.run(args)
        assert os.path.isfile(os.path.join(output_dir, "hc_model.zip"))

    def test_hc_eval_log_created_when_eval_step_freq_set(self, output_dir):
        """HC run with eval_step_freq > 0 completes and produces eval-logs.jsonl.

        Without IntervalPositionWrapper on the eval env this would raise a shape
        error inside evaluate_policy because the actor expects obs_dim + 1 inputs.
        """
        args = dataclasses.replace(
            self._base_args(output_dir),
            agent_type="hc",
            num_steps=200,
            eval_step_freq=100,
            n_eval_episodes=2,
        )
        runner.run(args)
        assert os.path.isfile(os.path.join(output_dir, "eval-logs.jsonl"))

    def test_run_delayed_baseline(self, output_dir):
        """run() with reward_model_type='none' completes and produces output files."""
        args = dataclasses.replace(
            self._base_args(output_dir),
            reward_model_type="none",
            reward_model_kwargs={},
        )
        runner.run(args)
        assert os.path.isfile(os.path.join(output_dir, "experiment-logs.jsonl"))
        assert os.path.isfile(os.path.join(output_dir, "sac_model.zip"))

    def test_eval_log_created_when_eval_step_freq_set(self, output_dir):
        """When eval_step_freq > 0, eval-logs.jsonl is created in output_dir."""
        args = dataclasses.replace(
            self._base_args(output_dir), eval_step_freq=100, n_eval_episodes=2
        )
        runner.run(args)
        assert os.path.isfile(os.path.join(output_dir, "eval-logs.jsonl"))

    def test_no_eval_log_when_eval_step_freq_zero(self, output_dir):
        """When eval_step_freq=0 (default), eval-logs.jsonl is not created."""
        args = self._base_args(output_dir)
        runner.run(args)
        assert not os.path.isfile(os.path.join(output_dir, "eval-logs.jsonl"))

    def test_exp_name_and_run_id_in_params_file(self, output_dir):
        """experiment-params.json contains exp_name and run_id fields."""
        args = dataclasses.replace(
            self._base_args(output_dir), exp_name="exp-007", run_id=3
        )
        runner.run(args)
        params_path = os.path.join(output_dir, "experiment-params.json")
        with open(params_path, encoding="utf-8") as params_file:
            params = json.load(params_file)
        assert params["exp_name"] == "exp-007"
        assert params["run_id"] == 3

    def _base_args(self, output_dir: str) -> runner.TrainingArgs:
        return runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=1,
            max_delay=1,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="ircr",
            update_every_n_steps=50,
            clear_buffer_on_update=False,
            reward_model_kwargs={"fifo_capacity": 500, "heap_capacity": 3},
            num_steps=200,
            sac_kwargs={
                "learning_rate": 3e-4,
                "buffer_size": 1000,
                "batch_size": 32,
                "gradient_steps": 1,
                "ent_coef": "auto_0.1",
                "verbose": 1,
            },
            log_episode_frequency=1,
            output_dir=output_dir,
            exp_name="exp-000",
            run_id=0,
            seed=42,
        )


class TestRewardObsLoggingCallback:
    def test_on_step_returns_true(self):
        callback = self._build_ro_callback()
        result = self._step_ro(callback, done=False, timestep=1)
        assert result is True

    def test_episode_count_increments_on_done(self):
        callback = self._build_ro_callback()
        self._step_ro(callback, done=True, timestep=1)
        assert callback._episode_count == 1

    def test_episode_steps_reset_after_done(self):
        callback = self._build_ro_callback()
        self._step_ro(callback, done=False, timestep=1)
        self._step_ro(callback, done=True, timestep=2)
        assert callback._episode_steps == 0

    def test_episode_rewards_reset_after_done(self):
        callback = self._build_ro_callback()
        self._step_ro(callback, done=False, timestep=1, reward=2.0)
        self._step_ro(callback, done=True, timestep=2, reward=3.0)
        assert callback._episode_rewards == []

    def test_logger_called_at_log_frequency(self):
        """Logs only on every log_episode_frequency-th completed episode.

        4 episodes with log_episode_frequency=2: only episodes 2 and 4 log;
        episodes 1 and 3 must be skipped by the modulo gate.
        """
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=2, train_logger=log_mock
        )
        for timestep in range(1, 9):
            done = timestep % 2 == 0
            self._step_ro(
                callback,
                done=done,
                timestep=timestep,
                return_val=1.0,
                reward=1.0,
            )
        logged_episodes = [call["episode"] for call in log_mock.log_calls]
        assert logged_episodes == [2, 4]
        assert all(
            call["info"]["training_complete"] is False for call in log_mock.log_calls
        )

    def test_training_end_logs_final_unlogged_episode(self):
        """_on_training_end() emits a final log for an episode skipped by the gate."""
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=2, train_logger=log_mock
        )
        callback._on_training_start()
        for timestep in range(1, 7):
            done = timestep % 2 == 0
            self._step_ro(
                callback,
                done=done,
                timestep=timestep,
                return_val=1.0,
                reward=1.0,
            )

        # Three episodes completed; gate=2 logs only episode 2.
        logged_during = [call["episode"] for call in log_mock.log_calls]
        assert logged_during == [2]

        callback._on_training_end()

        logged_total = [call["episode"] for call in log_mock.log_calls]
        assert logged_total == [2, 3]
        final_call = log_mock.log_calls[-1]
        assert final_call["info"]["training_complete"] is True
        assert final_call["steps"] == 2

    def test_training_end_no_duplicate_log_when_last_episode_already_logged(self):
        """_on_training_end() must not re-log if the final episode already passed the gate."""
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=1, train_logger=log_mock
        )
        callback._on_training_start()
        for timestep in range(1, 3):
            done = timestep == 2
            self._step_ro(
                callback,
                done=done,
                timestep=timestep,
                return_val=1.0,
                reward=1.0,
            )
        assert len(log_mock.log_calls) == 1
        callback._on_training_end()
        assert len(log_mock.log_calls) == 1

    def test_delayed_returns_logged_as_sum_of_rewards(self):
        """delayed_returns in logged info equals sum of per-step rewards for the episode."""
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=1, train_logger=log_mock
        )
        rewards = [1.5, 2.5, 0.5]
        for idx, reward in enumerate(rewards):
            done = idx == len(rewards) - 1
            callback.num_timesteps = idx + 1
            callback.locals = {
                "dones": np.array([done]),
                "infos": [{"true_episode_return": 10.0}],
                "rewards": np.array([reward]),
            }
            callback._on_step()

        assert len(log_mock.log_calls) == 1
        logged_info = log_mock.log_calls[0]["info"]
        assert "delayed_returns" in logged_info
        assert logged_info["delayed_returns"] == 4.5

    def test_delayed_returns_reset_between_episodes(self):
        """Each episode's delayed_returns reflects only that episode's rewards."""
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=1, train_logger=log_mock
        )
        for idx, reward in enumerate([1.0, 2.0]):
            callback.num_timesteps = idx + 1
            callback.locals = {
                "dones": np.array([idx == 1]),
                "infos": [{"true_episode_return": 0.0}],
                "rewards": np.array([reward]),
            }
            callback._on_step()

        for idx, reward in enumerate([4.0, 6.0]):
            callback.num_timesteps = idx + 3
            callback.locals = {
                "dones": np.array([idx == 1]),
                "infos": [{"true_episode_return": 0.0}],
                "rewards": np.array([reward]),
            }
            callback._on_step()

        assert log_mock.log_calls[0]["info"]["delayed_returns"] == 3.0
        assert log_mock.log_calls[1]["info"]["delayed_returns"] == 10.0

    def test_elapsed_seconds_logged(self):
        """elapsed_seconds is present and non-negative in each logged info dict."""
        log_mock = _MockLogger()
        callback = runner._RewardObsLoggingCallback(
            log_episode_frequency=1, train_logger=log_mock
        )
        callback._on_training_start()
        rewards = [1.0, 2.0, 0.5]
        for idx, reward in enumerate(rewards):
            done = idx == len(rewards) - 1
            callback.num_timesteps = idx + 1
            callback.locals = {
                "dones": np.array([done]),
                "infos": [{"true_episode_return": 5.0}],
                "rewards": np.array([reward]),
            }
            callback._on_step()

        assert len(log_mock.log_calls) == 1
        assert "elapsed_seconds" in log_mock.log_calls[0]["info"]
        assert log_mock.log_calls[0]["info"]["elapsed_seconds"] >= 0.0

    def _build_ro_callback(self, log_freq: int = 1) -> runner._RewardObsLoggingCallback:
        train_logger = _MockLogger()
        return runner._RewardObsLoggingCallback(
            log_episode_frequency=log_freq,
            train_logger=train_logger,  # type: ignore[arg-type]
        )

    def _step_ro(
        self,
        callback: runner._RewardObsLoggingCallback,
        done: bool,
        timestep: int,
        return_val: float = 1.0,
        reward: float = 0.0,
    ) -> bool:
        callback.num_timesteps = timestep
        callback.locals = {
            "dones": np.array([done]),
            "infos": [{"true_episode_return": return_val}],
            "rewards": np.array([reward]),
        }
        return callback._on_step()


class TestStepEvalCallback:
    def test_eval_fires_at_each_interval(self):
        """_on_step triggers evaluation at every eval_step_freq multiple."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=5, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation,
            "evaluate_policy",
            return_value=([1.0, 2.0, 3.0], [10, 10, 10]),
        ):
            for step in range(1, 11):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()

        assert len(eval_log.log_calls) == 2

    def test_eval_does_not_fire_between_intervals(self):
        """No eval fires on steps that are not multiples of eval_step_freq."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=10, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation, "evaluate_policy", return_value=([0.0], [5])
        ):
            for step in range(1, 9):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()

        assert len(eval_log.log_calls) == 0

    def test_training_end_fires_if_final_step_not_evaluated(self):
        """_on_training_end triggers an extra eval when the final step was not on the interval."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=5, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation,
            "evaluate_policy",
            return_value=([1.0, 2.0], [10, 10]),
        ):
            for step in range(1, 8):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()
            callback._on_training_end()

        # Eval at step 5 and then at training_end (step 7).
        assert len(eval_log.log_calls) == 2

    def test_training_end_skips_if_already_evaluated_at_final_step(self):
        """_on_training_end does not duplicate an eval when the final step was on the interval."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=5, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation,
            "evaluate_policy",
            return_value=([1.0, 2.0], [10, 10]),
        ):
            for step in range(1, 11):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()
            callback._on_training_end()

        # Evals at 5 and 10; training_end sees last_eval_steps == 10, skips.
        assert len(eval_log.log_calls) == 2

    def test_logged_entry_contains_mean_return(self):
        """Log entry returns field is the mean of episode_rewards."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=1, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation,
            "evaluate_policy",
            return_value=([1.0, 3.0], [10, 10]),
        ):
            callback.model = model
            callback.num_timesteps = 1
            callback._on_step()

        assert eval_log.log_calls[0]["returns"] == pytest.approx(2.0)

    def test_logged_entry_contains_std_and_n_eval_episodes(self):
        """Log entry info contains std_return and n_eval_episodes."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(
            eval_step_freq=1, n_eval_episodes=2, eval_log=eval_log
        )
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation,
            "evaluate_policy",
            return_value=([1.0, 3.0], [10, 10]),
        ):
            callback.model = model
            callback.num_timesteps = 1
            callback._on_step()

        info = eval_log.log_calls[0]["info"]
        assert info["std_return"] == pytest.approx(1.0)
        assert info["n_eval_episodes"] == 2

    def test_global_steps_matches_num_timesteps(self):
        """global_steps in the log entry equals num_timesteps at eval time."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=7, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation, "evaluate_policy", return_value=([2.0], [5])
        ):
            for step in range(1, 8):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()

        assert eval_log.log_calls[0]["global_steps"] == 7

    def test_eval_count_increments(self):
        """_eval_count tracks the number of evaluations performed."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=3, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation, "evaluate_policy", return_value=([1.0], [5])
        ):
            for step in range(1, 10):
                callback.model = model
                callback.num_timesteps = step
                callback._on_step()

        # Evals at steps 3, 6, 9.
        assert callback._eval_count == 3
        assert [call["episode"] for call in eval_log.log_calls] == [1, 2, 3]

    def test_elapsed_seconds_in_info(self):
        """elapsed_seconds is present and non-negative in eval log info."""
        eval_log = _MockLogger()
        callback = self._build_eval_cb(eval_step_freq=1, eval_log=eval_log)
        callback._on_training_start()
        model = _make_mock_sac()

        with unittest.mock.patch.object(
            runner.sb3_evaluation, "evaluate_policy", return_value=([1.0], [5])
        ):
            callback.model = model
            callback.num_timesteps = 1
            callback._on_step()

        assert "elapsed_seconds" in eval_log.log_calls[0]["info"]
        assert eval_log.log_calls[0]["info"]["elapsed_seconds"] >= 0.0

    def _build_eval_cb(
        self,
        eval_step_freq: int = 10,
        n_eval_episodes: int = 3,
        eval_log: Optional[Any] = None,
    ) -> runner.StepEvalCallback:
        if eval_log is None:
            eval_log = _MockLogger()
        return runner.StepEvalCallback(
            eval_env=unittest.mock.MagicMock(),
            eval_step_freq=eval_step_freq,
            n_eval_episodes=n_eval_episodes,
            eval_logger=eval_log,  # type: ignore[arg-type]
            algo_name="sac/test",
        )


class TestMakeRewardModel:
    @pytest.fixture()
    def pendulum_env(self):
        env = gym.make("Pendulum-v1")
        yield env
        env.close()

    def test_ircr_type_returns_ircr_instance(self, tmp_path, pendulum_env):
        args = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="ircr",
            reward_model_kwargs={"fifo_capacity": 500, "heap_capacity": 3},
            update_every_n_steps=100,
            clear_buffer_on_update=False,
            num_steps=100,
            sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
            seed=None,
        )
        model = runner._make_reward_model(args, pendulum_env)
        assert isinstance(model, ircr.IRCRRewardModel)

    def test_none_type_returns_none(self, tmp_path, pendulum_env):
        args = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="none",
            reward_model_kwargs={},
            update_every_n_steps=100,
            clear_buffer_on_update=False,
            num_steps=100,
            sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
            seed=None,
        )
        assert runner._make_reward_model(args, pendulum_env) is None

    def test_unknown_type_raises_value_error(self, tmp_path, pendulum_env):
        args = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="unknown_model",
            reward_model_kwargs={},
            update_every_n_steps=100,
            clear_buffer_on_update=False,
            num_steps=100,
            sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
            seed=None,
        )
        with pytest.raises(ValueError):
            runner._make_reward_model(args, pendulum_env)

    def test_dgra_type_returns_dgra_instance(self, tmp_path, pendulum_env):
        args = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="dgra",
            reward_model_kwargs={},
            update_every_n_steps=100,
            clear_buffer_on_update=False,
            num_steps=100,
            sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
            seed=None,
        )
        model = runner._make_reward_model(args, pendulum_env)
        assert isinstance(model, dgra.DGRARewardModel)

    def test_dgra_predicts_with_pendulum_dimensions(self, tmp_path, pendulum_env):
        """DGRARewardModel constructed from Pendulum env accepts its obs/action dims."""
        args = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="dgra",
            reward_model_kwargs={},
            update_every_n_steps=100,
            clear_buffer_on_update=False,
            num_steps=100,
            sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
            seed=None,
        )
        model = runner._make_reward_model(args, pendulum_env)
        pendulum_obs_dim = int(np.prod(pendulum_env.observation_space.shape))
        pendulum_action_dim = int(np.prod(pendulum_env.action_space.shape))
        obs = np.zeros((4, pendulum_obs_dim), dtype=np.float32)
        actions = np.zeros((4, pendulum_action_dim), dtype=np.float32)
        terminals = np.zeros(4, dtype=bool)

        result = model.predict(obs, actions, terminals)

        assert result.shape == (4,)


class TestMakeRewardModelReturnDecomposition:
    @pytest.fixture()
    def pendulum_env(self):
        env = gym.make("Pendulum-v1")
        yield env
        env.close()

    @pytest.mark.parametrize(
        ("reward_model_type", "expected_type"),
        [
            ("rrd", rrd.RRDRewardModel),
            ("diaster", diaster.DiasterRewardModel),
            ("rudder", rudder.RUDDERRewardModel),
        ],
    )
    def test_type_returns_instance_reading_buffer_actions(
        self, tmp_path, pendulum_env, reward_model_type, expected_type
    ):
        """Each new type builds its model and relabels on buffer-space actions."""
        args = _make_model_args(tmp_path, reward_model_type)
        model = runner._make_reward_model(args, pendulum_env)

        assert isinstance(model, expected_type)
        assert model.uses_replay_actions is True

    def test_models_answer_with_pendulum_dimensions(self, tmp_path, pendulum_env):
        """Pendulum's three observation and one action dimensions reach the models."""
        observations = np.zeros((4, 3), dtype=np.float32)
        next_observations = np.ones((4, 3), dtype=np.float32)
        actions = np.zeros((4, 1), dtype=np.float32)
        terminals = np.zeros(4, dtype=np.float32)

        rrd_model = runner._make_reward_model(
            _make_model_args(tmp_path, "rrd"), pendulum_env
        )
        diaster_model = runner._make_reward_model(
            _make_model_args(tmp_path, "diaster"), pendulum_env
        )
        rudder_model = runner._make_reward_model(
            _make_model_args(tmp_path, "rudder"), pendulum_env
        )

        assert rrd_model.predict_transitions(
            observations, actions, next_observations, terminals
        ).shape == (4,)
        assert diaster_model.predict(observations, actions, terminals).shape == (4,)
        assert rudder_model.episode_credits(
            observations, actions, episode_return=1.0
        ).shape == (4,)


class TestValidateAgentRewardModel:
    @pytest.mark.parametrize("reward_model_type", runner.REWARD_MODEL_TYPES)
    def test_listed_type_with_sac_is_accepted(self, tmp_path, reward_model_type: str):
        args = _validation_args(tmp_path, "sac", reward_model_type)
        runner._validate_agent_reward_model(args)

    def test_unlisted_type_raises_value_error(self, tmp_path):
        """A type absent from REWARD_MODEL_TYPES fails before any training."""
        args = _validation_args(tmp_path, "sac", "not_a_model")
        with pytest.raises(ValueError, match="Unknown reward_model_type"):
            runner._validate_agent_reward_model(args)

    def test_return_decomposition_types_with_sac_are_accepted(self, tmp_path):
        """The three new arms need no special handling beyond their branches."""
        for reward_model_type in ("rrd", "diaster", "rudder"):
            args = _validation_args(tmp_path, "sac", reward_model_type)
            runner._validate_agent_reward_model(args)

    def test_hc_ignores_the_reward_model_type(self, tmp_path):
        """_run_hc builds no reward model, and the campaign's arms inherit ircr."""
        args = _validation_args(tmp_path, "hc", "ircr")
        runner._validate_agent_reward_model(args)

    def test_rudder_with_buffer_reset_raises_value_error(self, tmp_path):
        """A buffer reset would drop the episode corpus RUDDER reads."""
        args = _validation_args(tmp_path, "sac", "rudder", clear_buffer_on_update=True)
        with pytest.raises(ValueError, match="clear_buffer_on_update"):
            runner._validate_agent_reward_model(args)

    def test_rudder_without_buffer_reset_is_accepted(self, tmp_path):
        """The supported configuration raises nothing."""
        args = _validation_args(tmp_path, "sac", "rudder")
        runner._validate_agent_reward_model(args)

    def test_dsa_with_sac_only_model_raises_value_error(self, tmp_path):
        """_run_dsa would build a DGRA model, so other types are rejected."""
        args = _validation_args(tmp_path, "dsa", "ircr")
        with pytest.raises(ValueError, match="agent_type='dsa' supports"):
            runner._validate_agent_reward_model(args)


class TestRudderEpisodeLogging:
    def test_logged_return_conserves_and_reports_predictor_error(self):
        """The log carries G and the predictor error that anchoring hides."""
        model = rudder.RUDDERRewardModel(obs_dim=3, action_dim=1, hidden_dim=4, seed=0)
        train_logger = _MockLogger()
        callback = _build_callback(
            reward_model=model, update_every=1000, train_logger=train_logger
        )
        sac = _make_mock_sac(obs_dim=3)
        rewards = [1.0, 2.0, 3.0]

        for step_idx, reward in enumerate(rewards):
            _step_callback(
                callback,
                sac,
                obs_before=np.full(3, step_idx, dtype=np.float32),
                action=np.zeros(1, dtype=np.float32),
                reward=reward,
                done=step_idx == len(rewards) - 1,
                num_timesteps=step_idx + 1,
            )

        info = train_logger.log_calls[0]["info"]
        trajectory = callback._last_episode_trajectory
        prefix_credits = model.episode_credits(
            trajectory.observations, trajectory.actions
        )
        assert info["estimated_return"] == pytest.approx(sum(rewards), abs=1e-5)
        assert info["return_prediction_error"] == pytest.approx(
            sum(rewards) - float(prefix_credits.sum()), abs=1e-5
        )


class TestPilotSpec:
    def test_pilot_spec_expands_to_the_three_arms(self):
        """The pilot spec runs one config per new reward model on Pendulum."""
        configs = runner._load_configs("specs/control-pilot-return-decomposition.json")

        assert [config.reward_model_type for config in configs] == [
            "rrd",
            "diaster",
            "rudder",
        ]
        assert {config.env for config in configs} == {"Pendulum-v1"}
        assert {config.num_steps for config in configs} == {60000}
        assert [config.exp_name for config in configs] == [
            "exp-000",
            "exp-001",
            "exp-002",
        ]


class TestControlBatchSpec:
    def test_campaign_spec_expands_and_validates(self):
        """Every config in specs/control-batch.json is accepted, 11 arms per env."""
        spec_path = pathlib.Path(__file__).parents[3] / "specs" / "control-batch.json"
        configs = runner._load_configs(str(spec_path), {"num_runs": 1})

        for config in configs:
            runner._validate_agent_reward_model(config)

        assert len(configs) == 44
        sac_types = sorted(
            config.reward_model_type
            for config in configs
            if config.env == "Pendulum-v1" and config.agent_type == "sac"
        )
        assert sac_types == sorted(
            ["none", "ircr", "dgra", "grd", "rrd", "diaster", "rudder"]
        )


class TestResolveDelayBounds:
    def test_no_flags_uses_code_defaults(self):
        """Omitting every delay flag falls back to the code default range."""
        bounds = runner._resolve_delay_bounds(
            delay=None, min_delay=None, max_delay=None
        )
        assert bounds == (3, 5)

    def test_delay_sets_both_bounds(self):
        """--delay alone produces a fixed delay."""
        bounds = runner._resolve_delay_bounds(delay=7, min_delay=None, max_delay=None)
        assert bounds == (7, 7)

    def test_min_and_max_delay_set_range(self):
        """A uniform range comes from the two bound flags."""
        bounds = runner._resolve_delay_bounds(delay=None, min_delay=15, max_delay=20)
        assert bounds == (15, 20)

    def test_explicit_bounds_override_delay(self):
        """--min-delay and --max-delay win over --delay on both bounds."""
        bounds = runner._resolve_delay_bounds(delay=7, min_delay=10, max_delay=20)
        assert bounds == (10, 20)

    def test_max_delay_combined_with_delay(self):
        """--max-delay widens the upper bound set by --delay."""
        bounds = runner._resolve_delay_bounds(delay=5, min_delay=None, max_delay=20)
        assert bounds == (5, 20)

    def test_unset_bound_falls_back_to_code_default(self):
        """A bound no flag names keeps its code default."""
        bounds = runner._resolve_delay_bounds(delay=None, min_delay=2, max_delay=None)
        assert bounds == (2, 5)

    def test_inverted_range_raises(self):
        """min_delay above the default max_delay is rejected at parse time."""
        with pytest.raises(ValueError, match="max_delay"):
            runner._resolve_delay_bounds(delay=None, min_delay=15, max_delay=None)

    def test_negative_delay_raises(self):
        """A negative bound is rejected at parse time."""
        with pytest.raises(ValueError, match="non-negative"):
            runner._resolve_delay_bounds(delay=-1, min_delay=None, max_delay=None)


class TestParseArgs:
    def test_defaults_are_valid_mapping(self, tmp_path):
        with unittest.mock.patch("sys.argv", ["prog", "--output-dir", str(tmp_path)]):
            args = runner.parse_single_cli()
        assert isinstance(args, dict)
        assert args["env"] == "MountainCarContinuous-v0"
        assert (args["min_delay"], args["max_delay"]) == (3, 5)

    def test_custom_env_and_delay(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--env",
                "Pendulum-v1",
                "--delay",
                "5",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            args = runner.parse_single_cli()
        assert args["env"] == "Pendulum-v1"
        assert (args["min_delay"], args["max_delay"]) == (5, 5)
        assert "delay" not in args

    def test_reward_model_kwarg_parsed(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--reward-model-kwarg",
                "fifo_capacity=500",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            args = runner.parse_single_cli()
        assert args["reward_model_kwargs"]["fifo_capacity"] == 500

    def test_agent_type_hc(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            ["prog", "--agent-type", "hc", "--output-dir", str(tmp_path)],
        ):
            args = runner.parse_single_cli()
        assert args["agent_type"] == "hc"

    def test_clear_buffer_flag(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            ["prog", "--clear-buffer-on-update", "--output-dir", str(tmp_path)],
        ):
            args = runner.parse_single_cli()
        assert args["clear_buffer_on_update"] is True

    def test_none_reward_model_type_accepted(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            ["prog", "--reward-model-type", "none", "--output-dir", str(tmp_path)],
        ):
            args = runner.parse_single_cli()
        assert args["reward_model_type"] == "none"

    def test_sac_kwarg_parsed(self, tmp_path):
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--sac-kwarg",
                "buffer_size=100000",
                "--sac-kwarg",
                "ent_coef=auto_0.1",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            args = runner.parse_single_cli()
        assert args["sac_kwargs"]["buffer_size"] == 100000
        assert args["sac_kwargs"]["ent_coef"] == "auto_0.1"

    def test_sac_kwarg_empty_when_not_provided(self, tmp_path):
        with unittest.mock.patch("sys.argv", ["prog", "--output-dir", str(tmp_path)]):
            args = runner.parse_single_cli()
        assert args["sac_kwargs"] == {}


class TestDelayFlags:
    def test_delay_flag_reaches_training_args(self, tmp_path):
        """--delay 7 produces a fixed delay of 7 steps in the generated config."""
        with unittest.mock.patch(
            "sys.argv", ["prog", "--delay", "7", "--output-dir", str(tmp_path)]
        ):
            single_cli = runner.parse_single_cli()
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert (configs[0].min_delay, configs[0].max_delay) == (7, 7)

    def test_min_and_max_delay_flags_reach_training_args(self, tmp_path):
        """--min-delay and --max-delay reach the generated config as a range."""
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--min-delay",
                "15",
                "--max-delay",
                "20",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            single_cli = runner.parse_single_cli()
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert (configs[0].min_delay, configs[0].max_delay) == (15, 20)

    def test_bound_flags_override_delay_flag(self, tmp_path):
        """--max-delay overrides the upper bound implied by --delay."""
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--delay",
                "5",
                "--max-delay",
                "20",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            single_cli = runner.parse_single_cli()
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert (configs[0].min_delay, configs[0].max_delay) == (5, 20)

    def test_absent_delay_flags_keep_code_defaults(self, tmp_path):
        """Without delay flags the generated config keeps the (3, 5) default."""
        with unittest.mock.patch("sys.argv", ["prog", "--output-dir", str(tmp_path)]):
            single_cli = runner.parse_single_cli()
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert (configs[0].min_delay, configs[0].max_delay) == (3, 5)

    def test_inverted_delay_flags_raise(self, tmp_path):
        """min-delay above max-delay fails at parse time, not at sampling time."""
        with unittest.mock.patch(
            "sys.argv",
            [
                "prog",
                "--min-delay",
                "20",
                "--max-delay",
                "15",
                "--output-dir",
                str(tmp_path),
            ],
        ):
            with pytest.raises(ValueError, match="max_delay"):
                runner.parse_single_cli()


class TestGenerateConfigs:
    def test_single_run_produces_one_config(self, tmp_path):
        """num_runs=1 produces exactly one TrainingArgs."""
        single_cli = self._make_single_cli(tmp_path)
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert len(configs) == 1
        assert isinstance(configs[0], runner.TrainingArgs)

    def test_multi_run_produces_correct_count(self, tmp_path):
        """num_runs=3 produces three TrainingArgs instances."""
        single_cli = self._make_single_cli(tmp_path)
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 3})
        assert len(configs) == 3

    def test_multi_run_produces_unique_output_dirs(self, tmp_path):
        """Each run gets a distinct output_dir containing its run index."""
        single_cli = self._make_single_cli(tmp_path)
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 3})
        dirs = [cfg.output_dir for cfg in configs]
        assert len(set(dirs)) == 3
        assert "run-000" in dirs[0]
        assert "run-001" in dirs[1]
        assert "run-002" in dirs[2]

    def test_multi_run_produces_unique_seeds(self, tmp_path):
        """Each run receives a distinct seed when num_runs > 1."""
        single_cli = self._make_single_cli(tmp_path)
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 3})
        seeds = [cfg.seed for cfg in configs]
        assert len(set(seeds)) == 3

    def test_cli_args_override_defaults(self, tmp_path):
        """Custom env, delay, and reward_model_type are preserved in produced configs."""
        single_cli = {
            **self._make_single_cli(tmp_path),
            "env": "Pendulum-v1",
            "max_delay": 7,
            "reward_model_type": "none",
        }
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 1})
        assert configs[0].env == "Pendulum-v1"
        assert configs[0].max_delay == 7
        assert configs[0].reward_model_type == "none"

    def test_exp_name_and_run_id_set_in_single_cli_mode(self, tmp_path):
        """Single-CLI mode always uses exp-000; run_id increments per run."""
        single_cli = self._make_single_cli(tmp_path)
        configs = runner._generate_configs(single_cli, exec_kwargs={"num_runs": 3})
        assert all(cfg.exp_name == "exp-000" for cfg in configs)
        assert [cfg.run_id for cfg in configs] == [0, 1, 2]

    def _make_single_cli(self, tmp_path: Any) -> Mapping[str, Any]:
        """Minimal single_cli dict equivalent to a parsed CLI invocation.

        Mirrors what parse_single_cli() returns: max_episode_steps has been
        folded into env_kwargs, and output_dir / seed are present as top-level keys.
        """
        return {
            "env": "MountainCarContinuous-v0",
            "min_delay": 3,
            "max_delay": 5,
            "env_kwargs": {"max_episode_steps": 2500},
            "reward_model_type": "ircr",
            "update_every_n_steps": 1000,
            "clear_buffer_on_update": False,
            "reward_model_kwargs": {},
            "agent_type": "sac",
            "sac_kwargs": {},
            "agent_kwargs": {},
            "seed": None,
            "num_steps": 50000,
            "log_episode_frequency": 1,
            "output_dir": str(tmp_path),
        }


class TestLoadConfigs:
    def test_single_experiment_single_run(self, tmp_path):
        """One experiment with num_runs=1 produces exactly one TrainingArgs."""
        config = _make_single_env_config(
            extra_env_fields={"min_delay": 2},
            output_dir=str(tmp_path),
            num_runs=1,
        )
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert len(configs) == 1
        assert configs[0].env == "Pendulum-v1"
        assert configs[0].min_delay == 2

    def test_num_runs_expands_entries(self, tmp_path):
        """num_runs=3 expands one experiment into three TrainingArgs."""
        config = _make_single_env_config(output_dir=str(tmp_path), num_runs=3)
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert len(configs) == 3

    def test_multiple_experiments_expanded(self, tmp_path):
        """Two experiments in one env each with num_runs=2 produces four configs total."""
        config = {
            "output_dir": str(tmp_path),
            "num_runs": 2,
            "environments": [
                {
                    "env": "Pendulum-v1",
                    "experiments": [{}, {}],
                }
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert len(configs) == 4

    def test_multiple_environments_expanded(self, tmp_path):
        """Two environments each with one experiment and num_runs=2 gives four configs."""
        config = {
            "output_dir": str(tmp_path),
            "num_runs": 2,
            "environments": [
                {"env": "Pendulum-v1", "experiments": [{}]},
                {"env": "MountainCarContinuous-v0", "experiments": [{}]},
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert len(configs) == 4

    def test_explicit_seed_passed_through_for_single_run(self, tmp_path):
        """An explicit seed with num_runs=1 is kept verbatim, not run through Seeder."""
        config = _make_single_env_config(
            extra_exp_fields={"seed": 99},
            output_dir=str(tmp_path),
            num_runs=1,
        )
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert configs[0].seed == 99

    def test_seeds_differ_across_runs(self, tmp_path):
        """Multiple runs for the same experiment receive different seeds."""
        config = _make_single_env_config(
            extra_exp_fields={"seed": 7},
            output_dir=str(tmp_path),
            num_runs=3,
        )
        configs = runner._load_configs(_write_config(tmp_path, config))
        seeds = [cfg.seed for cfg in configs]
        assert len(set(seeds)) == 3, "All seeds should be distinct across runs"

    def test_seeds_unique_across_environments(self, tmp_path):
        """The global exp offset ensures seeds do not repeat across different environments."""
        config = {
            "output_dir": str(tmp_path),
            "num_runs": 2,
            "environments": [
                {"env": "Pendulum-v1", "experiments": [{}]},
                {"env": "Pendulum-v1", "experiments": [{}]},
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        seeds = [cfg.seed for cfg in configs]
        assert len(set(seeds)) == len(seeds), "Seeds must be unique across environments"

    def test_output_dirs_include_env_label(self, tmp_path):
        """Output dirs embed the gym env ID and then exp/run indices."""
        config = _make_single_env_config(output_dir=str(tmp_path), num_runs=2)
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert configs[0].output_dir == str(
            tmp_path / "Pendulum-v1" / "exp-000" / "run-000"
        )
        assert configs[1].output_dir == str(
            tmp_path / "Pendulum-v1" / "exp-000" / "run-001"
        )

    def test_output_dirs_use_env_id_directly(self, tmp_path):
        """The gym env ID is used as-is as the directory label."""
        config = {
            "output_dir": str(tmp_path),
            "environments": [{"env": "Pendulum-v1", "experiments": [{}]}],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert "Pendulum-v1" in configs[0].output_dir

    def test_experiment_output_dir_overrides_top_level(self, tmp_path):
        """An experiment-level output_dir is used as the base path (env/exp/run subdirs are still appended)."""
        exp_dir = str(tmp_path / "custom")
        config = _make_single_env_config(
            extra_exp_fields={"output_dir": exp_dir},
            output_dir=str(tmp_path),
            num_runs=2,
        )
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert all(cfg.output_dir.startswith(exp_dir) for cfg in configs)

    def test_top_level_shared_fields_applied_to_all(self, tmp_path):
        """Top-level fields serve as defaults for all environments and experiments."""
        config = {
            "output_dir": str(tmp_path),
            "max_delay": 10,
            "environments": [
                {"env": "Pendulum-v1", "experiments": [{}, {}]},
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert all(cfg.max_delay == 10 for cfg in configs)

    def test_env_field_overrides_top_level_default(self, tmp_path):
        """An environment entry can override a top-level shared field."""
        config = {
            "output_dir": str(tmp_path),
            "min_delay": 5,
            "environments": [
                {"env": "Pendulum-v1", "min_delay": 2, "experiments": [{}]},
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert configs[0].min_delay == 2

    def test_experiment_field_overrides_env_default(self, tmp_path):
        """An experiment entry can override an environment-level field."""
        config = {
            "output_dir": str(tmp_path),
            "environments": [
                {
                    "env": "Pendulum-v1",
                    "min_delay": 5,
                    "experiments": [{"min_delay": 2}],
                }
            ],
        }
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert configs[0].min_delay == 2

    def test_returns_training_args_instances(self, tmp_path):
        """All returned objects are TrainingArgs dataclass instances."""
        config = _make_single_env_config(output_dir=str(tmp_path))
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert all(isinstance(cfg, runner.TrainingArgs) for cfg in configs)

    def test_exp_name_and_run_id_set_correctly(self, tmp_path):
        """exp_name is shared across runs; run_id is unique within an experiment."""
        config = _make_single_env_config(output_dir=str(tmp_path), num_runs=3)
        configs = runner._load_configs(_write_config(tmp_path, config))
        assert all(cfg.exp_name == "exp-000" for cfg in configs)
        assert [cfg.run_id for cfg in configs] == [0, 1, 2]


class TestLoadConfigsPrecedence:
    """Argument precedence: code defaults < batch file < CLI args."""

    def test_cli_num_runs_overrides_file_num_runs(self, tmp_path):
        """CLI --num-runs overrides the top-level num_runs in the batch file."""
        config = _make_single_env_config(output_dir=str(tmp_path), num_runs=3)
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            exec_kwargs={"num_runs": 5},
        )
        assert len(configs) == 5

    def test_cli_num_runs_overrides_env_level_num_runs(self, tmp_path):
        """CLI --num-runs overrides num_runs set at the environment level."""
        config = {
            "output_dir": str(tmp_path),
            "environments": [
                {"env": "Pendulum-v1", "num_runs": 2, "experiments": [{}]},
            ],
        }
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            exec_kwargs={"num_runs": 4},
        )
        assert len(configs) == 4

    def test_file_num_steps_not_overridden_by_absent_cli_arg(self, tmp_path):
        """File num_steps is preserved when the user did not pass --num-steps (None)."""
        config = {
            "output_dir": str(tmp_path),
            "num_steps": 99999,
            "environments": [{"env": "Pendulum-v1", "experiments": [{}]}],
        }
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            common_kwargs={"num_steps": None},
        )
        assert configs[0].num_steps == 99999

    def test_cli_num_steps_overrides_file(self, tmp_path):
        """CLI --num-steps overrides num_steps set in the batch file."""
        config = {
            "output_dir": str(tmp_path),
            "num_steps": 99999,
            "environments": [{"env": "Pendulum-v1", "experiments": [{}]}],
        }
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            common_kwargs={"num_steps": 1000},
        )
        assert configs[0].num_steps == 1000

    def test_cli_num_steps_overrides_env_level_field(self, tmp_path):
        """CLI --num-steps overrides num_steps even when set at the environment level."""
        config = {
            "output_dir": str(tmp_path),
            "environments": [
                {"env": "Pendulum-v1", "num_steps": 99999, "experiments": [{}]},
            ],
        }
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            common_kwargs={"num_steps": 1000},
        )
        assert configs[0].num_steps == 1000

    def test_cli_output_dir_overrides_file(self, tmp_path):
        """CLI --output-dir overrides the output_dir in the batch file."""
        cli_dir = str(tmp_path / "cli")
        config = {
            "output_dir": str(tmp_path / "file"),
            "environments": [{"env": "Pendulum-v1", "experiments": [{}]}],
        }
        configs = runner._load_configs(
            _write_config(tmp_path, config),
            common_kwargs={"output_dir": cli_dir},
        )
        assert configs[0].output_dir.startswith(cli_dir)


class TestBatchDelayOverrides:
    @pytest.mark.parametrize(
        ("delay_flags", "expected_bounds"),
        [
            (["--delay", "12"], (12, 12)),
            (["--min-delay", "6"], (6, 9)),
            (["--max-delay", "10"], (5, 10)),
            (["--min-delay", "6", "--max-delay", "15"], (6, 15)),
            (["--delay", "12", "--max-delay", "15"], (12, 15)),
        ],
    )
    def test_cli_delay_flags_override_experiment_config(
        self, tmp_path, delay_flags, expected_bounds
    ):
        """Explicit delay flags override experiment-level delay fields."""
        config_path = self._write_delay_config(tmp_path)
        batch_args = runner.parse_batch_cli(
            ["--config-file", config_path, *delay_flags]
        )
        delay_overrides = runner._resolve_batch_delay_overrides(
            delay=batch_args.delay,
            min_delay=batch_args.min_delay,
            max_delay=batch_args.max_delay,
        )

        configs = runner._load_configs(config_path, common_kwargs=delay_overrides)

        assert (configs[0].min_delay, configs[0].max_delay) == expected_bounds

    def test_omitted_delay_flags_preserve_experiment_config(self, tmp_path):
        """Absent CLI delay flags leave file-provided bounds unchanged."""
        config_path = self._write_delay_config(tmp_path)
        batch_args = runner.parse_batch_cli(["--config-file", config_path])
        delay_overrides = runner._resolve_batch_delay_overrides(
            delay=batch_args.delay,
            min_delay=batch_args.min_delay,
            max_delay=batch_args.max_delay,
        )

        configs = runner._load_configs(config_path, common_kwargs=delay_overrides)

        assert (configs[0].min_delay, configs[0].max_delay) == (5, 9)

    def test_cli_delay_override_with_invalid_merged_range_raises(self, tmp_path):
        """A CLI lower bound above the configured upper bound fails during loading."""
        config_path = self._write_delay_config(tmp_path)
        batch_args = runner.parse_batch_cli(
            ["--config-file", config_path, "--min-delay", "10"]
        )
        delay_overrides = runner._resolve_batch_delay_overrides(
            delay=batch_args.delay,
            min_delay=batch_args.min_delay,
            max_delay=batch_args.max_delay,
        )

        with pytest.raises(ValueError, match="max_delay"):
            runner._load_configs(config_path, common_kwargs=delay_overrides)

    def test_main_applies_batch_delay_flags(self, tmp_path):
        """Batch CLI delay flags reach the configs passed to run_batch()."""
        config_path = self._write_delay_config(tmp_path)
        argv = [
            "runner.py",
            "--config-file",
            config_path,
            "--delay",
            "12",
            "--max-delay",
            "15",
        ]
        with (
            unittest.mock.patch("sys.argv", argv),
            unittest.mock.patch.object(runner, "run_batch") as mock_run_batch,
        ):
            runner.main()

        configs = mock_run_batch.call_args.args[0]
        assert (configs[0].min_delay, configs[0].max_delay) == (12, 15)

    def _write_delay_config(self, tmp_path):
        config = _make_single_env_config(
            extra_env_fields={"min_delay": 4, "max_delay": 8},
            extra_exp_fields={"min_delay": 5, "max_delay": 9},
            output_dir=str(tmp_path),
        )
        return _write_config(tmp_path, config)


class TestRunBatch:
    def test_debug_mode_calls_run_for_each_config(self, tmp_path):
        """In debug mode, run() is called once for each config, sequentially."""
        configs = [
            runner.TrainingArgs(
                env="Pendulum-v1",
                min_delay=2,
                max_delay=3,
                env_kwargs={"max_episode_steps": 50},
                reward_model_type="ircr",
                update_every_n_steps=50,
                clear_buffer_on_update=False,
                reward_model_kwargs={},
                num_steps=100,
                sac_kwargs={"buffer_size": 1000, "batch_size": 32, "gradient_steps": 1},
                log_episode_frequency=1,
                output_dir=str(tmp_path),
                exp_name="exp-000",
                run_id=idx,
                seed=idx,
            )
            for idx in range(3)
        ]
        with unittest.mock.patch("drmdp.control.runner.run") as mock_run:
            runner.run_batch(configs, mode="debug")
        assert mock_run.call_count == 3

    def test_local_mode_submits_one_future_per_config(self, tmp_path):
        """In local mode, ProcessPoolExecutor.submit() is called once per config."""
        configs = [
            runner.TrainingArgs(
                env="Pendulum-v1",
                min_delay=2,
                max_delay=3,
                env_kwargs={"max_episode_steps": 50},
                reward_model_type="ircr",
                update_every_n_steps=50,
                clear_buffer_on_update=False,
                reward_model_kwargs={},
                num_steps=100,
                sac_kwargs={"buffer_size": 1000, "batch_size": 32, "gradient_steps": 1},
                log_episode_frequency=1,
                output_dir=str(tmp_path),
                exp_name="exp-000",
                run_id=idx,
                seed=idx,
            )
            for idx in range(2)
        ]
        mock_future = unittest.mock.MagicMock()
        mock_future.result.return_value = None
        mock_executor = unittest.mock.MagicMock()
        mock_executor.__enter__ = unittest.mock.MagicMock(return_value=mock_executor)
        mock_executor.__exit__ = unittest.mock.MagicMock(return_value=False)
        mock_executor.submit.return_value = mock_future

        with (
            unittest.mock.patch(
                "drmdp.control.runner.concurrent.futures.ProcessPoolExecutor",
                return_value=mock_executor,
            ),
            unittest.mock.patch(
                "drmdp.control.runner.concurrent.futures.as_completed",
                return_value=iter([mock_future, mock_future]),
            ),
        ):
            runner.run_batch(configs, mode="local", max_workers=2)

        assert mock_executor.submit.call_count == 2

    def test_unknown_mode_falls_through_to_sequential(self, tmp_path):
        """An unrecognised mode string falls through to the sequential else branch."""
        config = runner.TrainingArgs(
            env="Pendulum-v1",
            min_delay=2,
            max_delay=3,
            env_kwargs={"max_episode_steps": 50},
            reward_model_type="ircr",
            update_every_n_steps=50,
            clear_buffer_on_update=False,
            reward_model_kwargs={},
            num_steps=100,
            sac_kwargs={"buffer_size": 1000, "batch_size": 32, "gradient_steps": 1},
            log_episode_frequency=1,
            output_dir=str(tmp_path),
            exp_name="exp-000",
            run_id=0,
        )
        with unittest.mock.patch("drmdp.control.runner.run") as mock_run:
            runner.run_batch([config], mode="unknown_mode")
        assert mock_run.call_count == 1


class TestParseRewardModelKwargs:
    def test_empty_list_returns_empty_mapping(self):
        """An empty input list produces an empty mapping."""
        result = runner.parse_reward_model_kwargs([])
        assert result == {}

    def test_int_value_parsed(self):
        """Integer strings are coerced to int."""
        result = runner.parse_reward_model_kwargs(["fifo_capacity=300000"])
        assert result["fifo_capacity"] == 300000
        assert isinstance(result["fifo_capacity"], int)

    def test_float_value_parsed(self):
        """Float strings are coerced to float."""
        result = runner.parse_reward_model_kwargs(["alpha=0.5"])
        assert result["alpha"] == pytest.approx(0.5)
        assert isinstance(result["alpha"], float)

    def test_bool_value_parsed(self):
        """Boolean literals True/False are coerced to bool."""
        result = runner.parse_reward_model_kwargs(["flag=True"])
        assert result["flag"] is True

    def test_string_fallback_for_non_literal(self):
        """Values that are not valid Python literals are kept as plain strings."""
        result = runner.parse_reward_model_kwargs(["mode=cosine"])
        assert result["mode"] == "cosine"
        assert isinstance(result["mode"], str)

    def test_multiple_pairs(self):
        """Multiple key=value pairs are all parsed into the same mapping."""
        result = runner.parse_reward_model_kwargs(
            ["fifo_capacity=300000", "heap_capacity=10"]
        )
        assert result == {"fifo_capacity": 300000, "heap_capacity": 10}


class _TrackingRewardModel(base.RewardModel):
    """Reward model that tracks update calls and returns a fixed constant."""

    def __init__(self, constant: float = 0.0):
        self._constant = constant
        self.update_calls: int = 0
        self.trajectories_received: List[base.Trajectory] = []

    def predict(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        terminals: np.ndarray,
    ) -> np.ndarray:
        del actions, terminals
        return np.full(len(observations), self._constant, dtype=np.float32)

    def update(self, trajectories: Sequence[base.Trajectory]) -> Mapping[str, float]:
        self.update_calls += 1
        self.trajectories_received.extend(trajectories)
        return {"buffer_size": float(len(self.trajectories_received))}


class _MockReplayBuffer:
    """Minimal replay buffer stub that records reset() calls."""

    def __init__(self):
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1


class _MockLogger:
    """Minimal ExperimentLogger stub."""

    def __init__(self):
        self.log_calls: List[Mapping[str, Any]] = []
        self.params: Optional[Any] = None

    def log(
        self,
        episode: int,
        steps: int,
        global_steps: int,
        returns: float,
        info: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.log_calls.append(
            {
                "episode": episode,
                "steps": steps,
                "global_steps": global_steps,
                "returns": returns,
                "info": info,
            }
        )


def _make_model_args(output_dir: Any, reward_model_type: str) -> runner.TrainingArgs:
    """TrainingArgs for exercising _make_reward_model on Pendulum dimensions."""
    return runner.TrainingArgs(
        env="Pendulum-v1",
        min_delay=2,
        max_delay=3,
        env_kwargs={"max_episode_steps": 50},
        reward_model_type=reward_model_type,
        reward_model_kwargs={},
        update_every_n_steps=100,
        clear_buffer_on_update=False,
        num_steps=100,
        sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
        log_episode_frequency=1,
        output_dir=str(output_dir),
        exp_name="exp-000",
        run_id=0,
        seed=None,
    )


def _validation_args(
    output_dir: Any,
    agent_type: str,
    reward_model_type: str,
    clear_buffer_on_update: bool = False,
) -> runner.TrainingArgs:
    return runner.TrainingArgs(
        env="Pendulum-v1",
        min_delay=2,
        max_delay=3,
        env_kwargs={"max_episode_steps": 50},
        reward_model_type=reward_model_type,
        reward_model_kwargs={},
        update_every_n_steps=100,
        clear_buffer_on_update=clear_buffer_on_update,
        num_steps=100,
        sac_kwargs={"buffer_size": 100, "batch_size": 32, "gradient_steps": 1},
        log_episode_frequency=1,
        output_dir=str(output_dir),
        exp_name="exp-000",
        run_id=0,
        seed=None,
        agent_type=agent_type,
    )


def _build_callback(
    reward_model: Optional[base.RewardModel] = None,
    update_every: int = 100,
    clear_buffer: bool = False,
    log_episode_freq: int = 1,
    train_logger: Any = None,
) -> runner.RewardModelUpdateCallback:
    """Construct a callback with sensible defaults for unit testing."""
    if reward_model is None:
        reward_model = _TrackingRewardModel()
    if train_logger is None:
        train_logger = _MockLogger()
    return runner.RewardModelUpdateCallback(
        reward_model=reward_model,
        update_every_n_steps=update_every,
        clear_buffer_on_update=clear_buffer,
        log_episode_frequency=log_episode_freq,
        train_logger=train_logger,
    )


def _make_mock_sac(obs_dim: int = 3) -> unittest.mock.MagicMock:
    """Return a minimal SAC mock with _last_obs and replay_buffer."""
    sac = unittest.mock.MagicMock()
    sac._last_obs = np.zeros((1, obs_dim), dtype=np.float32)
    sac.replay_buffer = _MockReplayBuffer()
    return sac


def _step_callback(
    callback: runner.RewardModelUpdateCallback,
    sac_model: Any,
    obs_before: np.ndarray,
    action: np.ndarray,
    reward: float,
    done: bool,
    num_timesteps: int,
) -> bool:
    """Simulate one SB3 callback step by setting required attributes/locals."""
    sac_model._last_obs = obs_before[np.newaxis]
    callback.model = sac_model
    callback.locals = {
        "actions": action[np.newaxis],
        "rewards": np.array([reward]),
        "dones": np.array([done]),
        "infos": [{}],
    }
    callback.num_timesteps = num_timesteps
    return callback._on_step()


def _write_config(tmp_path: Any, data: Mapping[str, Any]) -> str:
    """Serialise a batch-config dict to a temporary JSON file and return its path."""
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(data))
    return str(config_file)


def _make_single_env_config(
    extra_env_fields: Optional[Mapping[str, Any]] = None,
    extra_exp_fields: Optional[Mapping[str, Any]] = None,
    **top: Any,
) -> Mapping[str, Any]:
    """Build a minimal batch config with one env entry and one experiment entry."""
    env_entry: Dict[str, Any] = {"env": "Pendulum-v1"}
    if extra_env_fields:
        env_entry.update(extra_env_fields)
    exp_entry: Dict[str, Any] = {}
    if extra_exp_fields:
        exp_entry.update(extra_exp_fields)
    env_entry["experiments"] = [exp_entry]
    return {**top, "environments": [env_entry]}


class TestWithMaskedActorObs:
    def test_predict_applies_obs_mask(self):
        """Acting and evaluation see the same masked inputs as training batches."""

        class _RecordingSAC:
            def predict(
                self, observation, state=None, episode_start=None, deterministic=False
            ):
                return observation, state

        reward_model = unittest.mock.MagicMock()
        reward_model.obs_mask = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        masked_class = runner._with_masked_actor_obs(_RecordingSAC, reward_model)

        seen, _ = masked_class().predict(np.array([[3.0, 4.0, 5.0]]))

        np.testing.assert_array_equal(seen, [[3.0, 0.0, 5.0]])


class _RecordingRewardModel(base.RewardModel):
    """Keeps every trajectory the callback delivers; predicts zeros."""

    uses_replay_actions = True

    def __init__(self) -> None:
        self.trajectories: List[base.Trajectory] = []

    def predict(self, observations, actions, terminals):
        del actions, terminals
        return np.zeros(len(observations), dtype=np.float32)

    def update(self, trajectories):
        self.trajectories.extend(trajectories)
        return {}


class TestFitPredictInputConsistency:
    def test_fitting_inputs_match_replay_inputs(self):
        """What a model fits on equals what replay passes to predict, per step.

        Pendulum has action bound 2 and ends only by time limit, so this fails
        if fitting reads env-space actions or truncation-inclusive terminals.
        """
        import sbx

        env = gym.make("Pendulum-v1", max_episode_steps=50)
        reward_model = _RecordingRewardModel()
        sac = sbx.SAC(
            "MlpPolicy",
            env,
            replay_buffer_class=base.RelabelingReplayBuffer,
            replay_buffer_kwargs={"reward_model": reward_model},
            buffer_size=1_000,
            learning_starts=10_000,
            seed=0,
        )
        callback = runner.RewardModelUpdateCallback(
            reward_model=reward_model,
            update_every_n_steps=1,
            clear_buffer_on_update=False,
            log_episode_frequency=1_000,
            train_logger=unittest.mock.MagicMock(),
        )
        sac.learn(total_timesteps=150, callback=callback)

        trajectories = reward_model.trajectories
        assert len(trajectories) == 3
        num_steps = sum(len(traj.observations) for traj in trajectories)
        replay = buffers.ReplayBuffer._get_samples(
            sac.replay_buffer, np.arange(num_steps)
        )

        fitted_obs = np.concatenate([traj.observations for traj in trajectories])
        fitted_actions = np.concatenate([traj.fitting_actions for traj in trajectories])
        fitted_terminals = np.concatenate(
            [traj.replay_terminals for traj in trajectories]
        )
        np.testing.assert_allclose(fitted_obs, np.asarray(replay.observations))
        np.testing.assert_allclose(fitted_actions, np.asarray(replay.actions))
        np.testing.assert_array_equal(
            fitted_terminals.astype(np.float32),
            np.asarray(replay.dones).squeeze(-1),
        )
        # Guard the premise: env-space actions and raw terminals do differ here.
        raw_actions = np.concatenate([traj.actions for traj in trajectories])
        assert not np.allclose(raw_actions, fitted_actions)
        assert all(traj.terminals[-1] for traj in trajectories)

    @pytest.mark.parametrize("model_type", ["dgra", "grd", "rrd", "diaster", "rudder"])
    def test_action_regressing_models_use_replay_actions(self, model_type):
        """Models that fit rewards on actions must be queried in buffer space."""
        assert runner._REWARD_MODEL_CLASSES[model_type].uses_replay_actions

    @pytest.mark.parametrize(
        "model_type,fitted_actions",
        [
            ("dgra", lambda model: np.concatenate([w.actions for w in model._buffer])),
            ("grd", lambda model: model._stacked_acts[0].cpu().numpy()),
            ("rrd", lambda model: model._pool[0].actions),
            ("diaster", lambda model: model._buffer[0].actions),
            ("rudder", lambda model: model._episodes[0].actions),
        ],
    )
    def test_models_fit_on_replay_actions(self, model_type, fitted_actions):
        """Each model stores the buffer-space actions it will be queried with."""
        num_steps = 4
        actions = np.full((num_steps, 1), 2.0, dtype=np.float32)
        trajectory = base.Trajectory(
            observations=np.zeros((num_steps, 2), dtype=np.float32),
            actions=actions,
            env_rewards=np.ones(num_steps, dtype=np.float32),
            terminals=np.array([False] * (num_steps - 1) + [True]),
            infos=tuple({"interval_end": True} for _ in range(num_steps)),
            episode_return=float(num_steps),
            next_observations=np.zeros((num_steps, 2), dtype=np.float32),
            replay_actions=actions / 2.0,
        )
        model = runner._REWARD_MODEL_CLASSES[model_type](
            obs_dim=2, action_dim=1, device="cpu"
        )

        model.update([trajectory])

        np.testing.assert_allclose(fitted_actions(model), trajectory.replay_actions)
