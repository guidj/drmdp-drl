"""Device benchmark for the control experiments: GPU worker versus CPU.

Each benchmark cell is one short Pendulum run dispatched as a Ray task, so
the placement controls the hardware: ``gpu`` and ``gpu-node-cpu`` request the
GPU worker (the second hides the GPU, so the run uses that node's CPUs), and
``cpu-worker`` requests a CPU worker shaped like the campaign's workers.

A share level $N$ launches $N$ identical runs at once on the GPU worker, each
requesting ``num_gpus=1/N`` and an equal split of the node's CPUs, so $N$ runs
share one device (Ray fractional GPUs give no isolation: JAX preallocates
75% of device memory per process by default, so each process is capped at
$0.9/N$ of it). ``gpu`` at level $N$ and ``gpu-node-cpu`` at level $N$ use the
same CPU split, which makes aggregate throughput comparable. Groups run one
after another, so a group never contends with another group.

The reward model and the DSA history encoder resolve their device at run
time through ``--reward-model-device`` (default ``auto``: CUDA when
available, the CPU otherwise), so they follow the JAX learner onto a visible
GPU and stay on the CPU where none is visible; the recorded device line
shows what each cell actually used. The ``dsa-cpu-rm`` arm pins them to the
CPU, so a visible GPU moves only the JAX learner. Evaluation stays off (the
runner default) because evaluation rollouts are CPU environment stepping,
identical on every device, and would dilute the device effect being measured.

Run on the cluster via ``bin/sh/rjobs/benchmark-gpu.sh``.
Pass ``--local`` to run the cells as plain subprocesses without Ray, for
smoke-testing the command construction.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

# Pinned to the project's JAX version: the CUDA plugin must match the JAX
# build in use, or JAX fails at start-up.
JAX_CUDA_REQUIREMENT = "jax[cuda12]==0.5.3"
RUNNER_RELATIVE_PATH = pathlib.Path("src/drmdp/control/runner.py")
OUTPUT_ROOT = pathlib.Path("/tmp/drmdp-benchmark")
UPDATE_EVERY_N_STEPS = 500

# Mirrors the Pendulum entries of specs/control-batch.json; verbose is 0 so
# subprocess logs stay small, which does not change the training workload.
BASE_ARGUMENTS: Tuple[str, ...] = (
    "--env",
    "Pendulum-v1",
    "--max-episode-steps",
    "200",
    "--min-delay",
    "15",
    "--max-delay",
    "20",
    "--sac-kwarg",
    "learning_rate=1e-3",
    "--sac-kwarg",
    "buffer_size=100000",
    "--sac-kwarg",
    "gradient_steps=-1",
    "--sac-kwarg",
    "verbose=0",
    "--seed",
    "0",
    "--mode",
    "debug",
)

DGRA_ARGUMENTS: Tuple[str, ...] = (
    "--reward-model-type",
    "dgra",
    "--reward-model-kwarg",
    "max_buffer_size=50000",
    "--reward-model-kwarg",
    "train_epochs=10",
    "--reward-model-kwarg",
    "batch_size=64",
    "--reward-model-kwarg",
    "regu_lam=1.0",
    "--reward-model-kwarg",
    "learning_rate=0.001",
    "--reward-model-kwarg",
    "train_epochs_decay=1.0",
)

# The history encoder settings the campaign uses for every DSA arm; the
# history mode differs per arm and is prepended in ARMS.
DSA_ARGUMENTS: Tuple[str, ...] = (
    "--agent-kwarg",
    "latent_dim=32",
    "--agent-kwarg",
    "d_model=64",
    "--agent-kwarg",
    "nhead=4",
    "--agent-kwarg",
    "num_encoder_layers=2",
    "--agent-kwarg",
    "predictor_hidden_dim=256",
    "--agent-kwarg",
    "encoder_update_every_n_steps=2000",
    "--agent-kwarg",
    "encoder_train_epochs=5",
    "--agent-kwarg",
    "encoder_batch_size=64",
    "--agent-kwarg",
    "encoder_learning_rate=0.001",
    "--agent-kwarg",
    "max_history_buffer_size=10000",
)

ARMS: Dict[str, Tuple[str, ...]] = {
    "none": ("--reward-model-type", "none"),
    "ircr": (
        "--reward-model-type",
        "ircr",
        "--reward-model-kwarg",
        "fifo_capacity=300000",
        "--reward-model-kwarg",
        "heap_capacity=10",
    ),
    "dgra": DGRA_ARGUMENTS,
    "grd": (
        "--reward-model-type",
        "grd",
        "--reward-model-kwarg",
        "max_buffer_size=300",
        "--reward-model-kwarg",
        "train_epochs=10",
        "--reward-model-kwarg",
        "batch_size=4",
        "--reward-model-kwarg",
        "trans_batch_size=256",
        "--reward-model-kwarg",
        "dyn_weight=1.0",
        "--reward-model-kwarg",
        "sparsity_lam_diag=1e-06",
        "--reward-model-kwarg",
        "sparsity_lam_offdiag=1e-05",
        "--reward-model-kwarg",
        "learning_rate=0.0003",
        "--reward-model-kwarg",
        "train_epochs_decay=1.0",
    ),
    "hc": (
        "--agent-type",
        "hc",
        "--agent-kwarg",
        "history_hidden_size=48",
        "--agent-kwarg",
        "projection_dim=48",
        "--agent-kwarg",
        "reg_lambda=5.0",
    ),
    "dsa": (
        "--agent-type",
        "dsa",
        "--agent-kwarg",
        "history_mode=per_interval",
        *DGRA_ARGUMENTS,
        *DSA_ARGUMENTS,
    ),
    "dsa-sliding": (
        "--agent-type",
        "dsa",
        "--agent-kwarg",
        "history_mode=sliding_window",
        *DGRA_ARGUMENTS,
        *DSA_ARGUMENTS,
    ),
    # The dsa arm with the DGRA reward model and the history encoder pinned
    # to the CPU, so a visible GPU moves only the JAX learner; the plain dsa
    # arm resolves devices at run time and uses the GPU when one is visible.
    "dsa-cpu-rm": (
        "--agent-type",
        "dsa",
        "--agent-kwarg",
        "history_mode=per_interval",
        "--reward-model-device",
        "cpu",
        *DGRA_ARGUMENTS,
        *DSA_ARGUMENTS,
    ),
    "dsa-none": (
        "--agent-type",
        "dsa",
        "--reward-model-type",
        "none",
        "--agent-kwarg",
        "history_mode=per_interval",
        *DSA_ARGUMENTS,
    ),
    "rrd": ("--reward-model-type", "rrd"),
    "diaster": (
        "--reward-model-type",
        "diaster",
        "--reward-model-kwarg",
        "return_scale=10.0",
    ),
    "rudder": (
        "--reward-model-type",
        "rudder",
        "--reward-model-kwarg",
        "return_scale=100.0",
        "--reward-model-kwarg",
        "training_steps=10",
    ),
}

# The campaign's HC entry trains with minibatch 128; every other arm keeps
# the SB3 default of 256.
ARM_SAC_BATCH_SIZES: Dict[str, int] = {"hc": 128}
DEFAULT_SAC_BATCH_SIZE = 256

PLACEMENTS: Dict[str, Tuple[int, int]] = {
    "gpu": (1, 0),
    "gpu-node-cpu": (1, 0),
    "cpu-worker": (0, 4),
}

GPU_WORKER_CPUS = 14
# Fraction of device memory the shared processes may take in total.
GPU_MEMORY_BUDGET = 0.9

DEVICE_PROBE = (
    "import jax, torch; print('jax:', jax.devices()); "
    "print('torch_cuda:', torch.cuda.is_available())"
)


def repository_root() -> pathlib.Path:
    """Locate the repository root that ships the runner and its package."""
    candidate = pathlib.Path.cwd()
    if (candidate / RUNNER_RELATIVE_PATH).exists():
        return candidate
    import drmdp

    return pathlib.Path(drmdp.__file__).resolve().parents[1]


def run_cell(
    arm: str,
    placement: str,
    num_steps: int,
    install_jax_cuda: bool,
    share: int = 1,
    replica: int = 0,
    threads: int = 1,
    batch_size: Optional[int] = None,
) -> Dict[str, object]:
    """Run one benchmark cell and return its timing and device placement.

    Args:
        arm: Key of ``ARMS``.
        placement: Key of ``PLACEMENTS``.
        num_steps: Environment steps to train.
        install_jax_cuda: Install the CUDA plugin before a ``gpu`` run.
        share: Number of runs that use the device at the same time.
        replica: Index of this run within its group.
        threads: CPU threads this run may use for host-side work.
        batch_size: SAC minibatch size; None uses the arm's campaign value.
    """
    if batch_size is None:
        batch_size = ARM_SAC_BATCH_SIZES.get(arm, DEFAULT_SAC_BATCH_SIZE)
    root = repository_root()
    output_dir = OUTPUT_ROOT / f"{placement}-x{share}" / arm / f"replica-{replica}"
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(root / RUNNER_RELATIVE_PATH),
        *BASE_ARGUMENTS,
        *ARMS[arm],
        "--sac-kwarg",
        f"batch_size={batch_size}",
        "--num-steps",
        str(num_steps),
        "--update-every-n-steps",
        str(UPDATE_EVERY_N_STEPS),
        "--output-dir",
        str(output_dir),
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(root / "src"), environment.get("PYTHONPATH")) if path
    )
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[variable] = str(threads)
    if placement == "gpu":
        if install_jax_cuda:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--quiet",
                    JAX_CUDA_REQUIREMENT,
                ],
                check=True,
            )
        environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        environment["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(
            round(GPU_MEMORY_BUDGET / share, 3)
        )
    else:
        environment["JAX_PLATFORMS"] = "cpu"
        environment["CUDA_VISIBLE_DEVICES"] = ""

    probe = subprocess.run(
        [sys.executable, "-c", DEVICE_PROBE],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    start_time = time.monotonic()
    result = subprocess.run(
        command,
        cwd=str(root),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "arm": arm,
        "placement": placement,
        "share": share,
        "replica": replica,
        "threads": threads,
        "batch_size": batch_size,
        "num_steps": num_steps,
        "seconds": round(time.monotonic() - start_time, 1),
        "exit_code": result.returncode,
        "devices": probe.stdout.strip(),
        "stdout_tail": result.stdout[-1500:],
        "stderr_tail": result.stderr[-1500:],
    }


def install_cuda_plugin() -> str:
    """Install the CUDA plugin into the shared environment, once."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", JAX_CUDA_REQUIREMENT],
        check=True,
    )
    return "installed"


def summarize_group(
    arm: str,
    placement: str,
    share: int,
    num_steps: int,
    cells: Sequence[Mapping[str, object]],
) -> Dict[str, object]:
    """Aggregate the runs of one group into throughput figures.

    The group ends when its slowest run ends, so aggregate throughput is the
    total steps of all runs over the slowest run's seconds.
    """
    slowest = max(float(str(cell["seconds"])) for cell in cells)
    return {
        "arm": arm,
        "placement": placement,
        "share": share,
        "num_steps": num_steps,
        "group_seconds": slowest,
        "aggregate_steps_per_second": round(share * num_steps / slowest, 1),
        "per_run_steps_per_second": round(num_steps / slowest, 1),
        "exit_codes": [cell["exit_code"] for cell in cells],
        "devices": cells[0]["devices"],
        "batch_size": cells[0]["batch_size"],
    }


def parse_cli(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-steps", type=int, default=20000)
    parser.add_argument(
        "--arms", type=str, default=",".join(ARMS), help="Comma-separated subset"
    )
    parser.add_argument(
        "--placements",
        type=str,
        default=",".join(PLACEMENTS),
        help="Comma-separated subset",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--share-levels",
        type=str,
        default="1,2,4,7",
        help="Comma-separated numbers of runs that share the GPU worker's "
        "device (applies to gpu and gpu-node-cpu placements)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run cells as plain subprocesses without Ray (smoke testing)",
    )
    parser.add_argument(
        "--skip",
        type=str,
        default="",
        help="Comma-separated arm:placement:share cells to leave out, so a "
        "resubmitted job resumes where the previous one stopped",
    )
    return parser.parse_args(argv)


def push_results_to_gcs(results: object, stamp: str) -> Optional[str]:
    """Upload the results to the bucket (best effort).

    The bucket copy makes progress visible without the job logs; calls with
    one ``stamp`` overwrite each other, so partial results appear as the run
    progresses.
    """
    try:
        import google.cloud.storage

        blob = (
            google.cloud.storage.Client()
            .bucket("content-dl-clf-harness")
            .blob(f"drmdp-bench/{stamp}/benchmark-results.json")
        )
        blob.upload_from_string(json.dumps(results, indent=2))
        return f"gs://content-dl-clf-harness/{blob.name}"
    except Exception:
        return None


def run_group(
    arguments: argparse.Namespace,
    arm: str,
    placement: str,
    share: int,
) -> List[Dict[str, object]]:
    """Run ``share`` identical cells at once and return their results."""
    threads = max(1, GPU_WORKER_CPUS // share)
    if arguments.local:
        with concurrent.futures.ThreadPoolExecutor(share) as pool:
            return list(
                pool.map(
                    lambda replica: run_cell(
                        arm=arm,
                        placement=placement,
                        num_steps=arguments.num_steps,
                        install_jax_cuda=False,
                        share=share,
                        replica=replica,
                        threads=threads,
                        batch_size=arguments.batch_size,
                    ),
                    range(share),
                )
            )
    import ray

    if placement == "cpu-worker":
        task = ray.remote(num_cpus=4)(run_cell)
        return [
            ray.get(
                task.remote(
                    arm=arm,
                    placement=placement,
                    num_steps=arguments.num_steps,
                    install_jax_cuda=False,
                    threads=4,
                    batch_size=arguments.batch_size,
                )
            )
        ]
    task = ray.remote(num_gpus=1.0 / share, num_cpus=threads)(run_cell)
    return ray.get(
        [
            task.remote(
                arm=arm,
                placement=placement,
                num_steps=arguments.num_steps,
                install_jax_cuda=False,
                share=share,
                replica=replica,
                threads=threads,
                batch_size=arguments.batch_size,
            )
            for replica in range(share)
        ]
    )


def main() -> None:
    arguments = parse_cli()
    arms = [arm for arm in arguments.arms.split(",") if arm]
    placements = [
        placement for placement in arguments.placements.split(",") if placement
    ]
    unknown_arms = [arm for arm in arms if arm not in ARMS]
    unknown_placements = [
        placement for placement in placements if placement not in PLACEMENTS
    ]
    if unknown_arms or unknown_placements:
        raise SystemExit(f"unknown cells: {unknown_arms} {unknown_placements}")

    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    share_levels = [int(level) for level in arguments.share_levels.split(",") if level]
    skipped = {tuple(cell.split(":", 2)) for cell in arguments.skip.split(",") if cell}
    results: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []
    if not arguments.local:
        import ray

        ray.init(address="auto")
        if "gpu" in placements:
            # One installation for every GPU run: concurrent installs into
            # the shared environment would race.
            ray.get(ray.remote(num_gpus=1)(install_cuda_plugin).remote())

    for arm in arms:
        for placement in placements:
            for share in share_levels if placement != "cpu-worker" else [1]:
                if (arm, placement, str(share)) in skipped:
                    print(f"skipping {arm} on {placement} x{share}", flush=True)
                    continue
                print(f"running {arm} on {placement} x{share} ...", flush=True)
                cells = run_group(arguments, arm, placement, share)
                results.extend(cells)
                summaries.append(
                    summarize_group(arm, placement, share, arguments.num_steps, cells)
                )
                push_results_to_gcs({"groups": summaries, "runs": results}, stamp)

    print("\n## Benchmark results\n")
    print(
        "| arm | placement | runs sharing | group seconds | steps/s per run "
        "| aggregate steps/s | exit codes | devices |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for summary in summaries:
        devices = str(summary["devices"]).replace("\n", "; ")
        print(
            f"| {summary['arm']} | {summary['placement']} | {summary['share']} "
            f"| {summary['group_seconds']} | {summary['per_run_steps_per_second']} "
            f"| {summary['aggregate_steps_per_second']} | {summary['exit_codes']} "
            f"| {devices} |"
        )
    for result in results:
        if result["exit_code"] != 0:
            print(
                f"\n### stderr tail: {result['arm']} / {result['placement']} "
                f"x{result['share']} replica {result['replica']}"
            )
            print(str(result["stderr_tail"]))
    payload = {"groups": summaries, "runs": results}
    summary_path = pathlib.Path.cwd() / "benchmark-results.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nfull results: {summary_path}")
    # A second copy in the head's home directory survives the job's working
    # directory and can be fetched with `hendrix compute sync`.
    try:
        home_summary = pathlib.Path.home() / "benchmark-results.json"
        home_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"home copy: {home_summary}")
    except OSError:
        pass
    gcs_uri = push_results_to_gcs(payload, stamp)
    if gcs_uri:
        print(f"gcs copy: {gcs_uri}")


if __name__ == "__main__":
    main()
