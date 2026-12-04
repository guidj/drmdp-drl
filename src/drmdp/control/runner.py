"""
Off-policy SAC control with interleaved reward model learning or HC decomposition.

Two agent types are supported:

* ``sac`` (default): standard SAC with an optional pluggable reward model
  (e.g. IRCRRewardModel) that relabels replay buffer rewards at sample time.
  Pass ``--reward-model-type none`` to train SAC directly on delayed rewards
  without any reward model (delayed-rewards baseline).
* ``hc``: HC-decomposition SAC (Han et al., ICML 2022) that learns a
  decomposed Q-function Q^H(h_t) + Q^C(s_t, a_t) directly from the delayed
  environment rewards.  No separate reward model is used.

Usage (SAC + IRCR):
    python src/drmdp/control/runner.py --env MountainCarContinuous-v0 \\
        --delay 3 --num-steps 50000 --reward-model-type ircr \\
        --update-every-n-steps 1000 --output-dir /tmp/control-ircr

Usage (SAC delayed-rewards baseline, no reward model):
    python src/drmdp/control/runner.py --env MountainCarContinuous-v0 \\
        --delay 3 --num-steps 50000 --reward-model-type none \\
        --output-dir /tmp/control-delayed

Usage (HC):
    python src/drmdp/control/runner.py --env MountainCarContinuous-v0 \\
        --delay 3 --num-steps 50000 --agent-type hc \\
        --output-dir /tmp/control-hc
"""

import argparse
import ast
import concurrent.futures
import contextlib
import dataclasses
import json
import logging
import os
import tempfile
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)

import numpy as np
import ray
from stable_baselines3.common import base_class, buffers, callbacks
from stable_baselines3.common import evaluation as sb3_evaluation

from drmdp import core, envs, logger, ray_utils, rewdelay
from drmdp.control import base, dgra, diaster, dsa, grd, hc, ircr, rrd, rudder


@dataclasses.dataclass(frozen=True)
class TrainingArgs:
    """Configuration for the off-policy control loop.

    Attributes:
        env: Gymnasium environment name.
        min_delay: Minimum number of reward delay steps.
        max_delay: Maximum number of reward delay steps.
        env_kwargs: Keyword arguments forwarded to ``gym.make()`` (e.g.
            ``{"max_episode_steps": 2500}``).
        reward_model_type: Reward model identifier; one of
            ``REWARD_MODEL_TYPES``. "none" trains directly on delayed rewards
            with no model instantiated. Only used when ``agent_type="sac"``.
        update_every_n_steps: Call reward_model.update() every N env steps.
            Only used when ``agent_type="sac"``.
        clear_buffer_on_update: Reset SAC's replay buffer after each reward
            model update. Rejected for the "rudder" model, whose replay buffer
            keeps an episode corpus that a reset would orphan. Only used when
            ``agent_type="sac"``.
        reward_model_kwargs: Keyword arguments forwarded to the reward model
            constructor. Only used when ``agent_type="sac"``.
        num_steps: Total environment steps to train for.
        sac_kwargs: Keyword arguments forwarded to the SAC or HCSAC constructor
            (e.g. ``{"buffer_size": 100_000, "ent_coef": "auto_0.1"}``).
            ``replay_buffer_class``, ``replay_buffer_kwargs``, ``seed``, and
            ``max_delay`` (HC) are set by the runner and cannot be overridden here.
        log_episode_frequency: Log to ExperimentLogger every N completed episodes.
            1 logs every episode (default); N>1 logs every Nth episode.
        eval_step_freq: Evaluate the greedy policy every N env steps on a clean
            (undelayed) environment. 0 disables step-based evaluation.
        n_eval_episodes: Number of episodes per evaluation when eval_step_freq > 0.
        output_dir: Directory for logs and the saved SAC model.
        seed: Random seed for reproducibility.
        agent_type: Agent algorithm. "sac" uses standard SAC with a reward
            model; "hc" uses HC-decomposition SAC without a reward model.
        agent_kwargs: Keyword arguments forwarded to the agent constructor.
            Used when ``agent_type="hc"`` (e.g. ``history_hidden_size``,
            ``reg_lambda``). ``max_delay`` is ignored in favour of the
            value set in this class.
        non_stationary: Wrap the environment with non-stationary dynamics
            (episodic mass/friction randomisation, per-step gravity drift).
    """

    env: str
    min_delay: int
    max_delay: int
    reward_model_type: str
    update_every_n_steps: int
    clear_buffer_on_update: bool
    reward_model_kwargs: Mapping[str, Any]
    num_steps: int
    log_episode_frequency: int
    output_dir: str
    exp_name: str
    run_id: int
    eval_step_freq: int = 0
    n_eval_episodes: int = 10
    seed: Optional[int] = None
    agent_type: str = "sac"
    sac_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    agent_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    env_kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    non_stationary: bool = False
    reward_model_device: str = "auto"


class RewardModelUpdateCallback(callbacks.BaseCallback):
    """SB3 callback that builds episode trajectories and updates the reward model.

    Builds trajectories step-by-step from SB3 callback locals, appends
    completed episodes to a pending buffer, and flushes that buffer to
    the reward model every `update_every_n_steps` env steps.  Episode
    returns and reward model metrics are recorded via ExperimentLogger.
    """

    def __init__(
        self,
        reward_model: base.RewardModel,
        update_every_n_steps: int,
        clear_buffer_on_update: bool,
        log_episode_frequency: int,
        train_logger: logger.ExperimentLogger,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._reward_model = reward_model
        self._update_every_n_steps = update_every_n_steps
        self._clear_buffer_on_update = clear_buffer_on_update
        self._log_episode_frequency = log_episode_frequency
        self._train_logger = train_logger

        self._episode_obs: List[np.ndarray] = []
        self._episode_actions: List[np.ndarray] = []
        self._episode_replay_actions: List[np.ndarray] = []
        self._episode_next_obs: List[np.ndarray] = []
        self._episode_rewards: List[float] = []
        self._episode_terminals: List[bool] = []
        self._episode_infos: List[Mapping[str, Any]] = []
        self._episode_steps: int = 0
        self._episode_count: int = 0
        self._last_logged_episode: int = 0

        self._pending_trajectories: List[base.Trajectory] = []
        self._last_model_metrics: Mapping[str, float] = {}
        self._reward_model_total_steps: int = 0
        self._last_update_step: int = 0
        self._start_time: float = 0.0

        self._last_episode_trajectory: Optional[base.Trajectory] = None
        self._last_episode_return: float = 0.0
        self._last_episode_delayed_return: float = 0.0
        self._last_episode_step_count: int = 0
        self._last_episode_global_steps: int = 0

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        obs_before = self.model._last_obs[0]
        action = self.locals["actions"][0]
        # SB3 passes the env-space action to env.step and stores the scaled
        # action in its replay buffer; new_obs is the observation after the
        # step, which resets on a terminal step with the next episode's first
        # state.
        buffer_action = self.locals.get("buffer_actions", self.locals["actions"])[0]
        new_obs_batch = self.locals.get("new_obs")
        if new_obs_batch is None:
            new_obs_batch = self.model._last_obs
        new_obs = np.asarray(new_obs_batch)[0]
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])
        info = dict(self.locals["infos"][0])

        next_obs = np.asarray(new_obs, dtype=np.float32)
        if done and "terminal_observation" in info:
            next_obs = np.asarray(info["terminal_observation"], dtype=np.float32)

        self._episode_obs.append(obs_before.copy())
        self._episode_actions.append(action.copy())
        self._episode_replay_actions.append(buffer_action.copy())
        self._episode_next_obs.append(next_obs.copy())
        self._episode_rewards.append(reward)
        self._episode_terminals.append(done)
        self._episode_infos.append(info)
        self._episode_steps += 1

        if done:
            self._on_episode_end()

        if (
            self.num_timesteps >= self._last_update_step + self._update_every_n_steps
            and len(self._pending_trajectories) > 0
        ):
            self._flush_pending_trajectories()
            self._last_update_step = self.num_timesteps

        return True

    def _on_training_end(self) -> None:
        if len(self._pending_trajectories) > 0:
            self._flush_pending_trajectories()
        if (
            self._episode_count > self._last_logged_episode
            and self._last_episode_trajectory is not None
        ):
            self._log_episode(training_complete=True)

    def _on_episode_end(self) -> None:
        """Finalise the current episode and log if on schedule."""
        trajectory = base.Trajectory(
            observations=np.stack(self._episode_obs),
            actions=np.stack(self._episode_actions),
            env_rewards=np.array(self._episode_rewards, dtype=np.float32),
            terminals=np.array(self._episode_terminals),
            infos=tuple(self._episode_infos),
            episode_return=float(sum(self._episode_rewards)),
            next_observations=np.stack(self._episode_next_obs),
            replay_actions=np.stack(self._episode_replay_actions),
        )
        self._pending_trajectories.append(trajectory)
        self._episode_count += 1

        true_episode_return = float(
            self.locals["infos"][0].get("true_episode_return", 0.0)
        )
        self._last_episode_trajectory = trajectory
        self._last_episode_return = true_episode_return
        self._last_episode_delayed_return = trajectory.episode_return
        self._last_episode_step_count = self._episode_steps
        self._last_episode_global_steps = self.num_timesteps

        if self._episode_count % self._log_episode_frequency == 0:
            self._log_episode()

        self._episode_obs = []
        self._episode_actions = []
        self._episode_replay_actions = []
        self._episode_next_obs = []
        self._episode_rewards = []
        self._episode_terminals = []
        self._episode_infos = []
        self._episode_steps = 0

    def _log_episode(self, training_complete: bool = False) -> None:
        assert self._last_episode_trajectory is not None
        trajectory = self._last_episode_trajectory
        actions = trajectory.actions
        terminals = trajectory.terminals
        if self._reward_model.uses_replay_actions:
            actions = trajectory.fitting_actions
            terminals = trajectory.replay_terminals
        extra_info: Dict[str, Any] = {}
        if isinstance(self._reward_model, rudder.RUDDERRewardModel):
            # Credits span a whole ordered episode, which a transition batch
            # cannot express. Anchoring makes the credits sum to the return, so
            # the predictor's own error is logged beside them.
            prefix_credits = self._reward_model.episode_credits(
                observations=trajectory.observations,
                actions=actions,
            )
            est_rewards = self._reward_model.episode_credits(
                observations=trajectory.observations,
                actions=actions,
                episode_return=trajectory.episode_return,
            )
            extra_info["return_prediction_error"] = trajectory.episode_return - float(
                prefix_credits.sum()
            )
        else:
            est_rewards = self._reward_model.predict_transitions(
                observations=trajectory.observations,
                actions=actions,
                next_observations=trajectory.next_observations,
                terminals=terminals,
            )
        info: Dict[str, Any] = {
            "sac_total_steps": self._last_episode_global_steps,
            "reward_model_total_steps": self._reward_model_total_steps,
            "delayed_returns": self._last_episode_delayed_return,
            "estimated_return": float(est_rewards.sum()),
            "reward_model": dict(self._last_model_metrics),
            "elapsed_seconds": time.time() - self._start_time,
            "training_complete": training_complete,
            **extra_info,
        }
        self._train_logger.log(
            episode=self._episode_count,
            steps=self._last_episode_step_count,
            global_steps=self._last_episode_global_steps,
            returns=self._last_episode_return,
            info=info,
        )
        self._last_logged_episode = self._episode_count

    def _flush_pending_trajectories(self) -> None:
        """Pass pending trajectories to the reward model and optionally clear the buffer."""
        start = time.monotonic()
        metrics = self._reward_model.update(self._pending_trajectories)
        self._last_model_metrics = dict(
            metrics, update_seconds=time.monotonic() - start
        )
        self._reward_model_total_steps += int(metrics.get("training_steps", 0))
        self._pending_trajectories = []
        if self._clear_buffer_on_update:
            self.model.replay_buffer.reset()


class _RewardObsLoggingCallback(callbacks.BaseCallback):
    """Lightweight episode logger for the Vanilla SAC and HC agents.

    Logs per-episode returns and step counts to ExperimentLogger at a
    configurable frequency.  Unlike RewardModelUpdateCallback, this callback
    does not interact with any reward model.
    """

    def __init__(
        self,
        log_episode_frequency: int,
        train_logger: logger.ExperimentLogger,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._log_episode_frequency = log_episode_frequency
        self._train_logger = train_logger
        self._episode_steps: int = 0
        self._episode_count: int = 0
        self._episode_rewards: List[float] = []
        self._last_logged_episode: int = 0
        self._start_time: float = 0.0

        self._last_episode_return: float = 0.0
        self._last_episode_delayed_return: float = 0.0
        self._last_episode_step_count: int = 0
        self._last_episode_global_steps: int = 0

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        self._episode_steps += 1
        self._episode_rewards.append(float(self.locals["rewards"][0]))
        if bool(self.locals["dones"][0]):
            self._on_episode_end()
        return True

    def _on_training_end(self) -> None:
        if self._episode_count > self._last_logged_episode:
            self._log_episode(training_complete=True)

    def _on_episode_end(self) -> None:
        self._episode_count += 1
        true_episode_return = float(
            self.locals["infos"][0].get("true_episode_return", 0.0)
        )
        self._last_episode_return = true_episode_return
        self._last_episode_delayed_return = float(sum(self._episode_rewards))
        self._last_episode_step_count = self._episode_steps
        self._last_episode_global_steps = self.num_timesteps

        if self._episode_count % self._log_episode_frequency == 0:
            self._log_episode()

        self._episode_steps = 0
        self._episode_rewards = []

    def _log_episode(self, training_complete: bool = False) -> None:
        info: Dict[str, Any] = {
            "total_steps": self._last_episode_global_steps,
            "delayed_returns": self._last_episode_delayed_return,
            "elapsed_seconds": time.time() - self._start_time,
            "training_complete": training_complete,
        }
        self._train_logger.log(
            episode=self._episode_count,
            steps=self._last_episode_step_count,
            global_steps=self._last_episode_global_steps,
            returns=self._last_episode_return,
            info=info,
        )
        self._last_logged_episode = self._episode_count


class StepEvalCallback(callbacks.BaseCallback):
    """SB3 callback that evaluates the greedy policy at fixed step intervals.

    Runs K deterministic episodes on a separate clean (undelayed) environment
    every eval_step_freq env steps and logs mean/std returns to eval_logger.
    """

    def __init__(
        self,
        eval_env: Any,
        eval_step_freq: int,
        n_eval_episodes: int,
        eval_logger: logger.ExperimentLogger,
        algo_name: str,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self._eval_env = eval_env
        self._eval_step_freq = eval_step_freq
        self._n_eval_episodes = n_eval_episodes
        self._eval_logger = eval_logger
        self._algo_name = algo_name
        self._eval_count: int = 0
        self._last_eval_steps: int = 0
        self._start_time: float = 0.0

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        if self._eval_step_freq > 0 and self.num_timesteps % self._eval_step_freq == 0:
            self._run_eval()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_eval_steps:
            self._run_eval()

    def _run_eval(self) -> None:
        episode_rewards, _ = sb3_evaluation.evaluate_policy(
            self.model,
            self._eval_env,
            n_eval_episodes=self._n_eval_episodes,
            deterministic=True,
            return_episode_rewards=True,
        )
        self._eval_count += 1
        params = self._eval_logger.params
        if params is not None:
            logging.info(
                "Eval env=%s algo=%s seed=%s step=%d :: mean_return=%.3f std=%.3f",
                getattr(params, "env", "?"),
                self._algo_name,
                getattr(params, "seed", "?"),
                self.num_timesteps,
                float(np.mean(episode_rewards)),
                float(np.std(episode_rewards)),
            )
        self._eval_logger.log(
            episode=self._eval_count,
            steps=0,
            global_steps=self.num_timesteps,
            returns=float(np.mean(episode_rewards)),
            info={
                "std_return": float(np.std(episode_rewards)),
                "n_eval_episodes": self._n_eval_episodes,
                "elapsed_seconds": time.time() - self._start_time,
            },
        )
        self._last_eval_steps = self.num_timesteps


# The single list of reward model identifiers: a class here, plus "none",
# is accepted on the CLI and in specs.
_REWARD_MODEL_CLASSES: Mapping[str, Callable[..., base.RewardModel]] = {
    "ircr": ircr.IRCRRewardModel,
    "dgra": dgra.DGRARewardModel,
    "grd": grd.GRDRewardModel,
    "rrd": rrd.RRDRewardModel,
    "diaster": diaster.DiasterRewardModel,
    "rudder": rudder.RUDDERRewardModel,
}

REWARD_MODEL_TYPES: Tuple[str, ...] = (*_REWARD_MODEL_CLASSES, "none")

# Models with PyTorch modules take a ``device``; IRCR is a buffer-level credit
# assigner with no network, so it has nothing to place on a device.
_DEVICE_AWARE_REWARD_MODEL_TYPES = frozenset(
    {"dgra", "grd", "rrd", "diaster", "rudder"}
)

# _run_dsa builds a DGRARewardModel for every type other than "none", so a
# type absent from this set would run as DGRA under a different label.
_DSA_REWARD_MODEL_TYPES = frozenset({"none", "dgra"})


def _validate_agent_reward_model(args: TrainingArgs) -> None:
    """Reject agent/reward-model pairs the runner would silently mislabel."""
    if args.reward_model_type not in REWARD_MODEL_TYPES:
        raise ValueError(
            f"Unknown reward_model_type: {args.reward_model_type!r}; expected "
            f"one of {list(REWARD_MODEL_TYPES)}"
        )
    if args.agent_type == "dsa" and args.reward_model_type not in (
        _DSA_REWARD_MODEL_TYPES
    ):
        raise ValueError(
            "agent_type='dsa' supports reward_model_type in "
            f"{sorted(_DSA_REWARD_MODEL_TYPES)}; got "
            f"{args.reward_model_type!r}"
        )
    if args.reward_model_type == "rudder" and args.clear_buffer_on_update:
        raise ValueError(
            "clear_buffer_on_update is not supported with reward_model_type="
            "'rudder': the reset would drop the episode corpus the buffer needs"
        )


def run(args: TrainingArgs) -> None:
    """Build environment and launch the configured agent to completion.

    The environment is wrapped with DelayedRewardWrapper (to aggregate rewards
    over windows) and ImputeMissingRewardWrapper (to replace None rewards with
    0.0 so SAC always receives a numeric value).
    """
    _validate_agent_reward_model(args)
    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.info("Training args: %s", args)

    delay = rewdelay.UniformDelay(min_delay=args.min_delay, max_delay=args.max_delay)
    env = envs.make_env(args.env, non_stationary=args.non_stationary, **args.env_kwargs)
    env = core.EnvMonitorWrapper(env)
    env = rewdelay.DelayedRewardWrapper(env, delay)
    env = rewdelay.ImputeMissingRewardWrapper(env, impute_value=0.0)

    with contextlib.ExitStack() as stack:
        train_logger = stack.enter_context(
            logger.ExperimentLogger(args.output_dir, params=args)
        )
        eval_env: Optional[Any] = None
        eval_logger: Optional[logger.ExperimentLogger] = None
        if args.eval_step_freq > 0:
            eval_env = core.EnvMonitorWrapper(
                envs.make_env(
                    args.env, non_stationary=args.non_stationary, **args.env_kwargs
                )
            )
            eval_logger = stack.enter_context(
                logger.ExperimentLogger(
                    args.output_dir,
                    params=args,
                    filename="eval-logs.jsonl",
                )
            )
        if args.agent_type == "dsa":
            _run_dsa(args, env, train_logger, eval_env, eval_logger)
        elif args.agent_type == "hc":
            _run_hc(args, env, train_logger, eval_env, eval_logger)
        else:
            _run_sac(args, env, train_logger, eval_env, eval_logger)


def _run_sac(
    args: TrainingArgs,
    env: Any,
    train_logger: logger.ExperimentLogger,
    eval_env: Optional[Any] = None,
    eval_logger: Optional[logger.ExperimentLogger] = None,
) -> None:
    """Train standard SAC with a reward model or directly on delayed rewards."""
    import sbx

    reward_model = _make_reward_model(args, env)
    replay_buffer_class: Type[buffers.ReplayBuffer]
    if isinstance(reward_model, ircr.IRCRRewardModel):
        replay_buffer_class = ircr.IRCRReplayBuffer
    elif isinstance(reward_model, rudder.RUDDERRewardModel):
        replay_buffer_class = rudder.RUDDERReplayBuffer
    else:
        replay_buffer_class = base.RelabelingReplayBuffer
    sac_class = sbx.SAC
    if reward_model is not None and reward_model.obs_mask is not None:
        sac_class = _with_masked_actor_obs(sbx.SAC, reward_model)
    sac = sac_class(
        "MlpPolicy",
        env,
        replay_buffer_class=replay_buffer_class,
        replay_buffer_kwargs={"reward_model": reward_model},
        seed=args.seed,
        **args.sac_kwargs,
    )
    training_callback = (
        RewardModelUpdateCallback(
            reward_model=reward_model,
            update_every_n_steps=args.update_every_n_steps,
            clear_buffer_on_update=args.clear_buffer_on_update,
            log_episode_frequency=args.log_episode_frequency,
            train_logger=train_logger,
        )
        if reward_model
        else _RewardObsLoggingCallback(
            log_episode_frequency=args.log_episode_frequency,
            train_logger=train_logger,
        )
    )
    eval_callback = (
        StepEvalCallback(
            eval_env,
            args.eval_step_freq,
            args.n_eval_episodes,
            eval_logger,
            algo_name=f"sac/{args.reward_model_type}",
        )
        if eval_env is not None and eval_logger is not None
        else None
    )
    callback = callbacks.CallbackList(
        [cb for cb in (training_callback, eval_callback) if cb is not None]
    )
    sac.learn(
        total_timesteps=args.num_steps,
        log_interval=4,
        callback=callback,
        progress_bar=True,
    )
    save_model(sac, path=os.path.join(args.output_dir, "sac_model.zip"))
    logging.info("Model saved to %s/sac_model", args.output_dir)


def _run_hc(
    args: TrainingArgs,
    env: Any,
    train_logger: logger.ExperimentLogger,
    eval_env: Optional[Any] = None,
    eval_logger: Optional[logger.ExperimentLogger] = None,
) -> None:
    """Train HC-decomposition SAC."""
    # IntervalPositionWrapper depends on info["interval_end"] from ImputeMissingRewardWrapper,
    # so it must be applied after that wrapper.
    env = hc.IntervalPositionWrapper(env, max_delay=args.max_delay)
    if eval_env is not None:
        eval_env = hc.IntervalPositionWrapper(eval_env, max_delay=args.max_delay)
    # Runner owns max_delay; strip from agent_kwargs so both IntervalPositionWrapper
    # and HCSAC (and its replay buffer) use the same value from the delay distribution.
    remaining_kwargs = {
        key: val for key, val in args.agent_kwargs.items() if key != "max_delay"
    }
    agent = hc.HCSAC(
        env,
        max_delay=args.max_delay,
        seed=args.seed,
        **{**args.sac_kwargs, **remaining_kwargs},
    )
    training_callback = _RewardObsLoggingCallback(
        log_episode_frequency=args.log_episode_frequency,
        train_logger=train_logger,
    )
    eval_callback = (
        StepEvalCallback(
            eval_env,
            args.eval_step_freq,
            args.n_eval_episodes,
            eval_logger,
            algo_name="hc",
        )
        if eval_env is not None and eval_logger is not None
        else None
    )
    callback = callbacks.CallbackList(
        [cb for cb in (training_callback, eval_callback) if cb is not None]
    )
    agent.learn(
        total_timesteps=args.num_steps,
        log_interval=4,
        callback=callback,
        progress_bar=True,
    )
    save_model(agent, path=os.path.join(args.output_dir, "hc_model.zip"))
    logging.info("Model saved to %s/hc_model", args.output_dir)


def _run_dsa(
    args: TrainingArgs,
    env: Any,
    train_logger: logger.ExperimentLogger,
    eval_env: Optional[Any] = None,
    eval_logger: Optional[logger.ExperimentLogger] = None,
) -> None:
    """Train DSA: transformer history encoder + DGRA + SAC."""
    import sbx

    agent_kw = dict(args.agent_kwargs)
    latent_dim = int(agent_kw.pop("latent_dim", 32))
    history_mode = str(agent_kw.pop("history_mode", "per_interval"))
    d_model = int(agent_kw.pop("d_model", 64))
    nhead = int(agent_kw.pop("nhead", 4))
    num_encoder_layers = int(agent_kw.pop("num_encoder_layers", 2))
    predictor_hidden_dim = int(agent_kw.pop("predictor_hidden_dim", 256))
    encoder_update_every_n_steps = int(
        agent_kw.pop("encoder_update_every_n_steps", 2000)
    )
    encoder_train_epochs = int(agent_kw.pop("encoder_train_epochs", 5))
    encoder_batch_size = int(agent_kw.pop("encoder_batch_size", 64))
    encoder_learning_rate = float(agent_kw.pop("encoder_learning_rate", 1e-3))
    max_history_buffer_size = int(agent_kw.pop("max_history_buffer_size", 10000))

    action_dim = int(np.prod(env.action_space.shape))

    env = hc.IntervalPositionWrapper(env, max_delay=args.max_delay)
    if eval_env is not None:
        eval_env = hc.IntervalPositionWrapper(eval_env, max_delay=args.max_delay)

    obs_dim_with_pos = int(np.prod(env.observation_space.shape))
    sa_dim = obs_dim_with_pos + action_dim

    env = dsa.LatentAugmentedObsWrapper(env, latent_dim=latent_dim)

    history_encoder = dsa.HistoryEncoder(
        sa_dim=sa_dim,
        obs_dim=obs_dim_with_pos,
        action_dim=action_dim,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=num_encoder_layers,
        latent_dim=latent_dim,
        max_len=args.max_delay,
        predictor_hidden_dim=predictor_hidden_dim,
        device=args.reward_model_device,
    )

    reward_model: Optional[base.RewardModel] = None
    if args.reward_model_type != "none":
        reward_model = dgra.DGRARewardModel(
            obs_dim=obs_dim_with_pos,
            action_dim=action_dim,
            device=args.reward_model_device,
            **args.reward_model_kwargs,
        )

    sac = sbx.SAC(
        "MlpPolicy",
        env,
        replay_buffer_class=dsa.DSAReplayBuffer,
        replay_buffer_kwargs={
            "max_delay": args.max_delay,
            "history_encoder": history_encoder,
            "reward_model": reward_model,
            "raw_obs_dim": obs_dim_with_pos,
            "history_mode": history_mode,
        },
        seed=args.seed,
        **args.sac_kwargs,
    )

    training_callback = dsa.DSACallback(
        history_encoder=history_encoder,
        reward_model=reward_model,
        max_delay=args.max_delay,
        raw_obs_dim=obs_dim_with_pos,
        history_mode=history_mode,
        encoder_update_every_n_steps=encoder_update_every_n_steps,
        encoder_train_epochs=encoder_train_epochs,
        encoder_batch_size=encoder_batch_size,
        encoder_learning_rate=encoder_learning_rate,
        reward_model_update_every_n_steps=args.update_every_n_steps,
        clear_buffer_on_update=args.clear_buffer_on_update,
        log_episode_frequency=args.log_episode_frequency,
        train_logger=train_logger,
        max_history_buffer_size=max_history_buffer_size,
    )

    if eval_env is not None:
        eval_env = dsa.LatentAugmentedObsWrapper(eval_env, latent_dim=latent_dim)
        eval_env = dsa.DSAEvalWrapper(
            eval_env,
            history_encoder=history_encoder,
            max_delay=args.max_delay,
            latent_dim=latent_dim,
            obs_dim_before_augmentation=obs_dim_with_pos,
            action_dim=action_dim,
            history_mode=history_mode,
        )

    eval_callback = (
        StepEvalCallback(
            eval_env,
            args.eval_step_freq,
            args.n_eval_episodes,
            eval_logger,
            algo_name=f"dsa/{args.reward_model_type}",
        )
        if eval_env is not None and eval_logger is not None
        else None
    )
    callback = callbacks.CallbackList(
        [cb for cb in (training_callback, eval_callback) if cb is not None]
    )
    sac.learn(
        total_timesteps=args.num_steps,
        log_interval=4,
        callback=callback,
        progress_bar=True,
    )
    save_model(sac, path=os.path.join(args.output_dir, "dsa_model.zip"))
    logging.info("Model saved to %s/dsa_model", args.output_dir)


def _with_masked_actor_obs(
    sac_class: Type[Any], reward_model: base.RewardModel
) -> Type[Any]:
    """SAC whose actor sees observations under the reward model's obs_mask.

    ``RelabelingReplayBuffer`` masks the batches the policy trains on; acting
    and evaluation go through ``predict``, so it applies the same mask there
    and the actor never meets an input distribution it was not trained on.
    """

    class _MaskedActorObsSAC(sac_class):  # type: ignore[misc,valid-type]
        def predict(
            self,
            observation: Any,
            state: Any = None,
            episode_start: Any = None,
            deterministic: bool = False,
        ) -> Any:
            mask = reward_model.obs_mask
            if mask is not None:
                observation = np.asarray(observation) * mask
            return super().predict(observation, state, episode_start, deterministic)

    return _MaskedActorObsSAC


def _make_reward_model(args: TrainingArgs, env: Any) -> Optional[base.RewardModel]:
    """Instantiate the reward model specified in args.

    Args:
        args: Training configuration.
        env: Wrapped Gymnasium environment; supplies obs_dim and action_dim.

    Returns:
        The model, or None for the "none" type.

    Raises:
        ValueError: If the type is not registered.
    """
    if args.reward_model_type == "none":
        return None
    if args.reward_model_type not in _REWARD_MODEL_CLASSES:
        raise ValueError(f"Unknown reward_model_type: {args.reward_model_type!r}")
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    return _REWARD_MODEL_CLASSES[args.reward_model_type](
        obs_dim=obs_dim,
        action_dim=action_dim,
        **_device_kwarg(args.reward_model_type, args.reward_model_device),
        **args.reward_model_kwargs,
    )


def _device_kwarg(reward_model_type: str, device: str) -> Mapping[str, str]:
    """Keyword arguments placing the reward model's parameters on a device."""
    if reward_model_type in _DEVICE_AWARE_REWARD_MODEL_TYPES:
        return {"device": device}
    return {}


def run_batch(
    configs: Sequence[TrainingArgs],
    mode: str = "debug",
    max_workers: Optional[int] = None,
    ray_address: Optional[str] = None,
) -> None:
    """Launch multiple experiments under one of three execution backends.

    Args:
        configs: One TrainingArgs per experiment run (already expanded for num_runs).
        mode: "debug" runs sequentially in-process; "local" uses a ProcessPoolExecutor;
            "ray" submits Ray remote tasks.
        max_workers: Maximum parallel workers for local mode. None uses os.cpu_count().
        ray_address: Ray cluster address for ray mode. None starts a local Ray instance.
    """
    logging.info("Launching %d experiment(s) in %s mode.", len(configs), mode)
    for config in configs:
        _validate_agent_reward_model(config)
    if mode == "ray":
        ray.init(address=ray_address)
        task_refs = [_run_remote.remote(args) for args in configs]
        ray_utils.wait_till_completion(task_refs)
    elif mode == "local":
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers
        ) as executor:
            futures = [executor.submit(run, args) for args in configs]
            for future in concurrent.futures.as_completed(futures):
                future.result()
    else:
        for args in configs:
            run(args)


@ray.remote
def _run_remote(args: TrainingArgs) -> None:
    run(args)


def _load_configs(
    config_path: str,
    exec_kwargs: Mapping[str, Any] = {},
    common_kwargs: Mapping[str, Any] = {},
) -> List[TrainingArgs]:
    """Load and expand experiment configs from a JSON file.

    The config must have a top-level "environments" list. Top-level fields
    (except "environments", "output_dir", "num_runs") are global defaults.
    Environment-level fields override globals; experiment-level fields override
    environment-level. Seeds are generated via core.Seeder using a global counter
    that is unique across all (environment, experiment) pairs.
    """
    with open(config_path, encoding="utf-8") as config_file:
        raw = json.load(config_file)

    shared_fields = {key: value for key, value in raw.items() if key != "environments"}
    filtered_exec = {
        key: value for key, value in exec_kwargs.items() if value is not None
    }
    filtered_common = {
        key: value for key, value in common_kwargs.items() if value is not None
    }

    # Priority: CLI >> experiment >> env >> shared >> code defaults
    global_chain = core.ArgChain.pinned(
        [filtered_exec, filtered_common],
        [shared_fields],
    )
    configs = _expand_environments(raw["environments"], global_chain)
    for config in configs:
        _resolve_delay_bounds(
            delay=None,
            min_delay=config.min_delay,
            max_delay=config.max_delay,
        )
    return configs


def _expand_environments(
    environments: Sequence[Mapping[str, Any]],
    global_chain: core.ArgChain,
) -> List[TrainingArgs]:
    configs: List[TrainingArgs] = []
    global_exp_offset: int = 0
    for env_entry in environments:
        env_fields = {
            key: value
            for key, value in env_entry.items()
            if key not in ("experiments",)
        }
        env_chain = global_chain.prepend([env_fields])
        experiments = env_entry.get("experiments", [])

        configs.extend(
            _expand_experiments(
                experiments,
                env_chain,
                global_exp_offset=global_exp_offset,
            )
        )
        global_exp_offset += len(experiments)
    return configs


def _expand_experiments(
    experiments: Sequence[Mapping[str, Any]],
    base_chain: core.ArgChain,
    global_exp_offset: int = 0,
) -> List[TrainingArgs]:
    configs: List[TrainingArgs] = []
    for exp_idx, entry in enumerate(experiments):
        defaults = _default_training_args()
        chain = base_chain.prepend([entry])
        global_idx = global_exp_offset + exp_idx
        num_runs: int = chain.get("num_runs", 1)
        for run_idx in range(num_runs):
            merged = {key: chain.get(key, val) for key, val in defaults.items()}
            merged["exp_name"] = f"exp-{global_idx:03d}"
            merged["run_id"] = run_idx
            merged["seed"] = _resolve_seed(
                num_runs,
                base_seed=chain.get("seed"),
                exp_idx=global_idx,
                run_idx=run_idx,
            )
            merged["output_dir"] = _resolve_output_dir(
                exp_idx,
                run_idx,
                base_path=chain.get("output_dir"),
                env_label=chain.get("env"),
            )
            configs.append(TrainingArgs(**merged))
    return configs


def _resolve_seed(
    num_runs: int,
    base_seed: Optional[int],
    exp_idx: int,
    run_idx: int,
) -> Optional[int]:
    if num_runs == 1:
        return base_seed
    seeder_instance = base_seed if base_seed is not None else exp_idx
    return core.Seeder(instance=seeder_instance).get_seed(run_idx)


def _resolve_output_dir(
    exp_idx: int,
    run_idx: int,
    base_path: Optional[str] = None,
    env_label: Optional[str] = None,
) -> str:
    base = base_path or os.path.join(tempfile.gettempdir(), "drmdp-batch")
    parts: List[str] = []
    if env_label:
        parts.append(env_label)
    parts.extend([f"exp-{exp_idx:03d}", f"run-{run_idx:03d}"])
    return os.path.join(base, *parts)


def _default_training_args() -> Mapping[str, Any]:
    return {
        "env": "MountainCarContinuous-v0",
        "min_delay": 3,
        "max_delay": 5,
        "env_kwargs": {"max_episode_steps": 2500},
        "reward_model_type": "ircr",
        "update_every_n_steps": 1000,
        "clear_buffer_on_update": False,
        "reward_model_kwargs": {},
        "num_steps": 50000,
        "sac_kwargs": {},
        "log_episode_frequency": 1,
        "output_dir": tempfile.gettempdir(),
        "exp_name": "exp-000",
        "run_id": 0,
        "eval_step_freq": 500,
        "n_eval_episodes": 5,
        "seed": None,
        "agent_type": "sac",
        "agent_kwargs": {},
        "non_stationary": False,
        "reward_model_device": "auto",
    }


def _generate_configs(
    single_cli: Mapping[str, Any],
    exec_kwargs: Mapping[str, Any] = {},
    common_kwargs: Mapping[str, Any] = {},
) -> List[TrainingArgs]:
    configs: List[TrainingArgs] = []
    env_label: str = single_cli.get("env", "")
    base_seed: Optional[int] = single_cli.get("seed")
    output_dir: Optional[str] = single_cli.get("output_dir")
    num_runs: int = exec_kwargs.get("num_runs") or 1
    experiment_fields = {
        key: value
        for key, value in single_cli.items()
        if key not in ("output_dir", "seed") and value is not None
    }
    cli_overrides = {k: v for k, v in common_kwargs.items() if v is not None}
    chain = core.ArgChain([cli_overrides, experiment_fields, _default_training_args()])
    defaults = _default_training_args()
    for run_idx in range(num_runs):
        merged = {key: chain.get(key, val) for key, val in defaults.items()}
        merged["exp_name"] = "exp-000"
        merged["run_id"] = run_idx
        merged["seed"] = _resolve_seed(num_runs, base_seed, exp_idx=0, run_idx=run_idx)
        merged["output_dir"] = _resolve_output_dir(
            exp_idx=0,
            run_idx=run_idx,
            base_path=output_dir,
            env_label=env_label,
        )
        configs.append(TrainingArgs(**merged))
    return configs


def save_model(model: base_class.BaseAlgorithm, path: str) -> None:
    import io

    import tensorflow as tf

    model_bytes = io.BytesIO()
    model.save(model_bytes)

    with tf.io.gfile.GFile(path, "wb") as writable:
        writable.write(model_bytes.getvalue())


def main() -> None:
    """Parse command-line arguments and launch single or batch control loop."""
    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    common_args = parse_common_args()
    common_dict = vars(common_args)
    if common_dict.get("sac_kwargs") is not None:
        common_dict["sac_kwargs"] = parse_reward_model_kwargs(common_dict["sac_kwargs"])
    exec_args = parse_exec_args()
    batch_cli = parse_batch_cli()
    if batch_cli.config_file is not None:
        logging.info("Parsed args: %s", batch_cli)
        delay_overrides = _resolve_batch_delay_overrides(
            delay=batch_cli.delay,
            min_delay=batch_cli.min_delay,
            max_delay=batch_cli.max_delay,
        )
        configs = _load_configs(
            batch_cli.config_file,
            exec_kwargs=vars(exec_args),
            common_kwargs={**common_dict, **delay_overrides},
        )
    else:
        single_cli = parse_single_cli()
        logging.info("Parsed args: %s", single_cli)
        configs = _generate_configs(
            single_cli, exec_kwargs=vars(exec_args), common_kwargs=common_dict
        )
    run_batch(
        configs,
        mode=exec_args.mode,
        max_workers=exec_args.max_workers,
        ray_address=exec_args.ray_address,
    )


def _resolve_delay_bounds(
    delay: Optional[int],
    min_delay: Optional[int],
    max_delay: Optional[int],
) -> Tuple[int, int]:
    """Combine the delay flags into an explicit ``(min_delay, max_delay)`` pair.

    ``--delay`` sets both bounds; ``--min-delay`` and ``--max-delay`` take
    precedence on the bound each names. Bounds no flag sets fall back to the
    code defaults, so an inverted range is rejected here rather than at the
    first call to the delay sampler.

    Raises:
        ValueError: If a bound is negative or ``max_delay < min_delay``.
    """
    defaults = _default_training_args()
    resolved_min = min_delay if min_delay is not None else delay
    resolved_max = max_delay if max_delay is not None else delay
    resolved_min = defaults["min_delay"] if resolved_min is None else resolved_min
    resolved_max = defaults["max_delay"] if resolved_max is None else resolved_max

    if resolved_min < 0:
        raise ValueError(f"min_delay must be non-negative, got {resolved_min}")
    if resolved_max < resolved_min:
        raise ValueError(
            f"max_delay ({resolved_max}) must be greater than or equal to "
            f"min_delay ({resolved_min})"
        )
    return int(resolved_min), int(resolved_max)


def parse_single_cli() -> Mapping[str, Any]:
    """Parse command-line arguments into a TrainingArgs instance."""
    parser = argparse.ArgumentParser(
        description="Off-policy SAC control with interleaved reward model learning"
    )
    parser.add_argument(
        "--env",
        type=str,
        default="MountainCarContinuous-v0",
        help="Gymnasium environment name",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=None,
        help="Reward delay (number of steps); sets both the minimum and the "
        "maximum. Defaults to the code default range when omitted.",
    )
    parser.add_argument(
        "--min-delay",
        type=int,
        default=None,
        help="Minimum reward delay (number of steps); overrides --delay for "
        "the lower bound.",
    )
    parser.add_argument(
        "--max-delay",
        type=int,
        default=None,
        help="Maximum reward delay (number of steps); overrides --delay for "
        "the upper bound.",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=2500,
        help="Maximum steps per episode (None = environment default)",
    )
    parser.add_argument(
        "--reward-model-type",
        type=str,
        default="dgra",
        choices=list(REWARD_MODEL_TYPES),
        help="Reward model to use ('none' trains directly on delayed rewards)",
    )
    parser.add_argument(
        "--reward-model-kwarg",
        action="append",
        dest="reward_model_kwargs",
        default=[],
        metavar="KEY=VALUE",
        help="Reward-model-specific keyword argument (repeatable). "
        "Values are parsed via ast.literal_eval; unrecognised literals "
        "are kept as strings. E.g. --reward-model-kwarg max_buffer_size=200",
    )
    parser.add_argument(
        "--reward-model-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for the PyTorch reward model and the DSA history "
        "encoder; 'auto' (the default) uses CUDA when available and the CPU "
        "otherwise, while 'cpu' and 'cuda' pin one device ('cuda' fails "
        "when CUDA is unavailable)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--agent-type",
        type=str,
        default="sac",
        choices=["sac", "hc", "dsa"],
        help="Agent algorithm: 'sac' (default), 'hc' (HC-decomposition SAC), "
        "or 'dsa' (transformer history encoder + DGRA)",
    )
    parser.add_argument(
        "--agent-kwarg",
        action="append",
        dest="agent_kwargs",
        default=[],
        metavar="KEY=VALUE",
        help="Agent-specific keyword argument (repeatable). "
        "Values are parsed via ast.literal_eval; unrecognised literals "
        "are kept as strings. E.g. --agent-kwarg key=value",
    )

    args, argv = parser.parse_known_args()
    common_args = parse_common_args(argv)
    args_dict = {**vars(args), **vars(common_args)}
    args_dict["reward_model_kwargs"] = parse_reward_model_kwargs(
        args_dict["reward_model_kwargs"]
    )
    args_dict["agent_kwargs"] = parse_reward_model_kwargs(args_dict["agent_kwargs"])
    args_dict["sac_kwargs"] = parse_reward_model_kwargs(
        args_dict.get("sac_kwargs") or []
    )
    args_dict["env_kwargs"] = {"max_episode_steps": args_dict.pop("max_episode_steps")}
    args_dict["min_delay"], args_dict["max_delay"] = _resolve_delay_bounds(
        delay=args_dict.pop("delay", None),
        min_delay=args_dict.pop("min_delay", None),
        max_delay=args_dict.pop("max_delay", None),
    )
    return args_dict


def parse_common_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments into a TrainingArgs instance."""
    parser = argparse.ArgumentParser(
        description="Off-policy SAC control with interleaved reward model learning"
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=None,
        help="Total environment steps to train for",
    )
    parser.add_argument(
        "--update-every-n-steps",
        type=int,
        default=1000,
        help="Update the reward model every N environment steps",
    )
    parser.add_argument(
        "--clear-buffer-on-update",
        action="store_true",
        default=False,
        help="Reset SAC replay buffer after each reward model update",
    )
    parser.add_argument(
        "--sac-kwarg",
        action="append",
        dest="sac_kwargs",
        default=None,
        metavar="KEY=VALUE",
        help="SAC constructor keyword argument (repeatable). "
        "Values are parsed via ast.literal_eval; unrecognised literals "
        "are kept as strings. E.g. --sac-kwarg buffer_size=100000 --sac-kwarg ent_coef=auto_0.1",
    )
    parser.add_argument(
        "--log-episode-frequency",
        type=int,
        default=None,
        help="Log to ExperimentLogger every N completed episodes (default: 1, every episode)",
    )
    parser.add_argument(
        "--eval-step-freq",
        type=int,
        default=None,
        help="Evaluate the greedy policy every N env steps (0 = disabled)",
    )
    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=None,
        help="Number of evaluation episodes per step-based evaluation",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for logs and saved model",
    )
    parser.add_argument(
        "--non-stationary",
        action="store_true",
        default=None,
        help="Wrap environment with non-stationary dynamics (episodic mass/friction/gravity perturbation)",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def parse_exec_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Off-policy SAC control with interleaved reward model learning"
    )
    parser.add_argument(
        "--mode", type=str, default="debug", choices=["debug", "local", "ray"]
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=None,
        help="Number of runs",
    )
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--ray-address", type=str, default=None)
    args, _ = parser.parse_known_args(argv)
    return args


def parse_reward_model_kwargs(
    pairs: Sequence[str],
) -> Mapping[str, Any]:
    """Convert a list of 'key=value' strings into a keyword-argument mapping.

    Values are parsed with ast.literal_eval so that integers, floats, and
    booleans are returned with their native types.  Strings that cannot be
    parsed as literals are kept as-is.
    """
    kwargs: Dict[str, Any] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            value: Any = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        kwargs[key] = value
    return kwargs


def _resolve_batch_delay_overrides(
    delay: Optional[int],
    min_delay: Optional[int],
    max_delay: Optional[int],
) -> Dict[str, int]:
    """Return only explicitly supplied delay bounds for batch CLI precedence."""
    overrides: Dict[str, int] = {}
    if delay is not None:
        overrides.update(min_delay=delay, max_delay=delay)
    if min_delay is not None:
        overrides["min_delay"] = min_delay
    if max_delay is not None:
        overrides["max_delay"] = max_delay

    for name, value in overrides.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    if "min_delay" in overrides and "max_delay" in overrides:
        _resolve_delay_bounds(
            delay=None,
            min_delay=overrides["min_delay"],
            max_delay=overrides["max_delay"],
        )
    return overrides


def parse_batch_cli(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Parse batch flags; other single-run flags are ignored here."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config-file", type=str, default=None)
    parser.add_argument("--delay", type=int, default=None)
    parser.add_argument("--min-delay", type=int, default=None)
    parser.add_argument("--max-delay", type=int, default=None)
    args, _ = parser.parse_known_args(argv)
    return args


if __name__ == "__main__":
    main()
