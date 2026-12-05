"""Time Diaster reward-model updates when N training processes share one GPU.

Each process builds a HalfCheetah-sized Diaster model (64 episodes of 1000
steps, obs 17, action 6), then times score-network and step-reward-network
gradient steps. A full update at the reference schedule is 1000 + 1000 steps.

Out-of-memory handling: a process that runs out of GPU memory reports it and
exits instead of hanging the others. The group is recorded with ``"oom": true``
and larger groups are skipped (``--keep-going`` tries them anyway). The first
group also reports how many processes the GPU's memory should hold.
"""

import argparse
import json
import multiprocessing as mp
import queue as queue_lib
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

OBS_DIM, ACT_DIM, T, EPISODES = 17, 6, 1000, 64
UPDATE_BUDGET_SECONDS = 388.0  # 240 h over 1000 updates, minus ~476 s non-reward time
SETUP_TIMEOUT_SECONDS = 600.0


def worker(device: str, score_steps: int, step_steps: int, barrier, queue) -> None:
    """Run the timing in one process; always put exactly one result on the queue."""
    import torch

    try:
        queue.put(_time_one_process(device, score_steps, step_steps, barrier))
    except threading.BrokenBarrierError:
        queue.put({"error": "another process failed before timing started"})
    except Exception as error:  # noqa: BLE001 - reported to the parent
        oom = isinstance(error, torch.cuda.OutOfMemoryError) or (
            "out of memory" in str(error).lower()
        )
        barrier.abort()
        queue.put({"error": repr(error)[:300], "oom": oom})


def _time_one_process(
    device: str, score_steps: int, step_steps: int, barrier
) -> Dict[str, float]:
    import numpy as np
    import torch

    from drmdp.control import base, diaster

    torch.set_num_threads(1)
    model = diaster.DiasterRewardModel(
        OBS_DIM, ACT_DIM, subtraj_score_steps=0, step_updates=0, device=device, seed=0
    )
    rng = np.random.default_rng(0)
    trajectories = [
        base.Trajectory(
            observations=rng.normal(size=(T, OBS_DIM)).astype(np.float32),
            actions=rng.uniform(-1, 1, (T, ACT_DIM)).astype(np.float32),
            env_rewards=np.zeros(T, np.float32),
            terminals=np.zeros(T, bool),
            infos=tuple({} for _ in range(T)),
            episode_return=float(rng.normal() * 100),
            next_observations=rng.normal(size=(T, OBS_DIM)).astype(np.float32),
            replay_actions=None,
        )
        for _ in range(EPISODES)
    ]
    model.update(trajectories)
    batch = model._sample_batch()
    for _ in range(3):
        model._fit_scores(batch)
    torch.cuda.synchronize()
    barrier.wait(timeout=SETUP_TIMEOUT_SECONDS)

    start = time.perf_counter()
    for _ in range(score_steps):
        model._fit_scores(batch)
    torch.cuda.synchronize()
    score_seconds = (time.perf_counter() - start) / score_steps

    differences = model._ordered_differences(batch)
    start = time.perf_counter()
    for _ in range(step_steps):
        model._fit_step_rewards(batch, differences)
    torch.cuda.synchronize()
    step_seconds = (time.perf_counter() - start) / step_steps

    return {
        "score_step_s": score_seconds,
        "step_reward_step_s": step_seconds,
        "max_memory_mb": torch.cuda.max_memory_allocated() / 2**20,
    }


def gpu_total_memory_mb() -> Optional[float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return float(out.splitlines()[0]) if out else None


def sample_gpu(stop: threading.Event, samples: List[Dict[str, float]]) -> None:
    while not stop.is_set():
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if out:
            util, mem = out.splitlines()[0].split(",")
            samples.append({"util": float(util), "mem_mb": float(mem)})
        time.sleep(0.5)


def run_group(
    processes: int, score_steps: int, step_steps: int, timeout: float
) -> Dict[str, Any]:
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(processes)
    queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=worker, args=("cuda", score_steps, step_steps, barrier, queue)
        )
        for _ in range(processes)
    ]
    for proc in procs:
        proc.start()
    samples: List[Dict[str, float]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu, args=(stop, samples))
    sampler.start()
    results: List[Dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while len(results) < processes and time.monotonic() < deadline:
        try:
            results.append(queue.get(timeout=5))
        except queue_lib.Empty:
            # A process killed outright (e.g. by the OOM killer) never reports.
            dead = [proc for proc in procs if proc.exitcode not in (None, 0)]
            if len(results) + len(dead) >= processes:
                results.extend(
                    {"error": f"process exited with code {proc.exitcode}", "oom": None}
                    for proc in dead
                )
    stop.set()
    sampler.join()
    for proc in procs:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()

    peak_mem = max((sample["mem_mb"] for sample in samples), default=0.0)
    failures = [result for result in results if "error" in result]
    missing = processes - len(results)
    if failures or missing:
        return {
            "processes": processes,
            "oom": any(result.get("oom") for result in failures),
            "failed_processes": len(failures) + missing,
            "errors": sorted({result["error"] for result in failures})[:3]
            + (["timed out"] if missing else []),
            "gpu_mem_used_mb_peak": peak_mem,
        }

    score = max(result["score_step_s"] for result in results)
    step = max(result["step_reward_step_s"] for result in results)
    update = T * score + T * step
    busy = [sample["util"] for sample in samples if sample["util"] > 0]
    return {
        "processes": processes,
        "oom": False,
        "score_step_s_slowest": round(score, 4),
        "step_reward_step_s_slowest": round(step, 5),
        "update_s_slowest": round(update, 1),
        "fits_240h": update <= UPDATE_BUDGET_SECONDS,
        "updates_per_hour_all_processes": round(processes * 3600 / update, 1),
        "gpu_util_mean_pct": round(sum(busy) / len(busy), 1) if busy else 0.0,
        "gpu_mem_used_mb_peak": peak_mem,
        "torch_mem_per_process_mb": round(
            max(result["max_memory_mb"] for result in results), 1
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processes", type=int, nargs="+", default=[1, 2, 4, 8, 10, 13]
    )
    parser.add_argument("--score-steps", type=int, default=30)
    parser.add_argument("--step-steps", type=int, default=200)
    parser.add_argument(
        "--timeout", type=float, default=3600.0, help="seconds per group"
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="try larger groups after one runs out of memory",
    )
    args = parser.parse_args()
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    total_mb = gpu_total_memory_mb()
    for processes in sorted(args.processes):
        row = run_group(processes, args.score_steps, args.step_steps, args.timeout)
        if processes == 1 and total_mb and row.get("gpu_mem_used_mb_peak"):
            # nvidia-smi's figure includes the CUDA context, which every
            # process pays for again; leave 10% headroom.
            row["gpu_mem_total_mb"] = total_mb
            row["predicted_max_processes"] = int(
                0.9 * total_mb // row["gpu_mem_used_mb_peak"]
            )
        print(json.dumps(row), flush=True)
        if row["oom"] and not args.keep_going:
            print(
                json.dumps(
                    {
                        "stopped": f"out of memory at {processes} processes; "
                        "larger groups skipped (use --keep-going to try them)"
                    }
                ),
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
