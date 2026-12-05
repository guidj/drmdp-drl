"""Smoke one reward-model arm through runner.run and assert activity counters.

Usage: python bin/py/return_decomposition_smoke.py \
    <rrd|diaster|rudder> <num_steps> <output_dir>
Prints one JSON object: counters, wall time and peak resident memory.
"""

import json
import resource
import sys
import time
from typing import Any, Dict

import sbx

from drmdp.control import base, rudder, runner

counters: Dict[str, Any] = {
    "updates": 0,
    "relabeled_batches": 0,
    "relabeled_transitions": 0,
    "gradient_steps": 0,
}


created: Dict[str, Any] = {}


def main() -> None:
    arm, num_steps, output_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]

    original_predict = base.RelabelingReplayBuffer.sample
    original_train = sbx.SAC.train

    def counting_sample(self, batch_size, env=None):
        batch = original_predict(self, batch_size, env)
        counters["relabeled_batches"] += 1
        counters["relabeled_transitions"] += batch_size
        return batch

    def counting_train(self, gradient_steps, batch_size=64):
        counters["gradient_steps"] += int(gradient_steps)
        return original_train(self, gradient_steps, batch_size)

    base.RelabelingReplayBuffer.sample = counting_sample
    sbx.SAC.train = counting_train

    cls = runner._REWARD_MODEL_CLASSES[arm]
    original_update = cls.update

    def counting_update(self, trajectories):
        counters["updates"] += 1
        created["model"] = self
        return original_update(self, trajectories)

    cls.update = counting_update

    if arm == "rudder":
        original_rudder_sample = rudder.RUDDERReplayBuffer.sample

        def rudder_sample(self, batch_size, env=None):
            created["buffer"] = self
            counters["relabeled_batches"] += 1
            counters["relabeled_transitions"] += batch_size
            return original_rudder_sample(self, batch_size, env)

        rudder.RUDDERReplayBuffer.sample = rudder_sample

    args = runner.TrainingArgs(
        env="Pendulum-v1",
        min_delay=15,
        max_delay=20,
        env_kwargs={"max_episode_steps": 200},
        reward_model_type=arm,
        reward_model_kwargs={},
        update_every_n_steps=1000,
        clear_buffer_on_update=False,
        num_steps=num_steps,
        sac_kwargs={"learning_rate": 1e-3, "buffer_size": 100000, "gradient_steps": -1},
        log_episode_frequency=1,
        output_dir=output_dir,
        exp_name="exp-000",
        run_id=0,
        eval_step_freq=max(num_steps // 3, 1),
        n_eval_episodes=3,
        seed=0,
        agent_type="sac",
    )
    start = time.perf_counter()
    runner.run(args)
    wall = time.perf_counter() - start

    out = dict(counters, arm=arm, num_steps=num_steps, wall_seconds=round(wall, 1))
    out["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1
    )
    if "buffer" in created:
        out["rudder_relabel_stats"] = dict(created["buffer"].relabel_stats)
    assert counters["updates"] >= 2, "reward model fitted fewer than twice"
    assert counters["gradient_steps"] > 0, "SAC took no gradient steps"
    assert counters["relabeled_batches"] > 0, "no relabeled batch was sampled"
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
