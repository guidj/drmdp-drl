"""Ray job entrypoint for the GRU GPU benchmark.

Runs on a Hendrix cluster with one GPU worker. The script waits for the GPU
node to join, copies the benchmark code there, and runs it via Ray tasks.

Usage (submitted as a Ray job):
    python bin/py/rjobs/gru_gpu_bench.py [--timeout-minutes 30]

The script writes its output to stdout (captured by the Ray job log).
"""

import json
import os
import subprocess
import sys
import time

TIMEOUT_MINUTES = 30


def wait_for_gpu_node(timeout_minutes: int) -> bool:
    """Wait until a GPU node joins the Ray cluster."""
    import ray

    deadline = time.time() + timeout_minutes * 60
    while time.time() < deadline:
        resources = ray.cluster_resources()
        if resources.get("GPU", 0) >= 1:
            print(f"GPU node joined: {resources}", flush=True)
            return True
        time.sleep(10)
    print(f"NO GPU NODE after {timeout_minutes} min", flush=True)
    return False


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-minutes", type=int, default=TIMEOUT_MINUTES)
    args = parser.parse_args()

    import ray

    ray.init(address="auto")
    dashboard = ray.get_runtime_context().worker.node_ip_address
    print(f"dashboard http://{dashboard}:8265", flush=True)

    if not wait_for_gpu_node(args.timeout_minutes):
        print(ray.cluster_resources())
        sys.exit(1)

    # Run the benchmarks as Ray tasks on the GPU node.
    @ray.remote(num_gpus=1, num_cpus=1)
    def run_on_gpu():
        """Run the full benchmark suite on the GPU worker."""
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        )

        out_dir = "/tmp/gru-bench-results"
        os.makedirs(out_dir, exist_ok=True)

        # nvidia-smi
        smi = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True
        ).stdout
        with open(os.path.join(out_dir, "nvidia-smi.txt"), "w") as handle:
            handle.write(smi)
        print(smi, flush=True)

        # 1. Check: all variants match current code
        print("=== CHECK ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "drmdp.perf.gru_bench" if _has_module("drmdp.perf.gru_bench") else "gru_bench",
                "--device", "cuda",
                "--check",
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "check.jsonl")

        # 2. Single-run timings
        print("=== SINGLE ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _bench_script(),
                "--device", "cuda",
                "--variants", "torch-split", "torch-stacked", "torch-compile",
                "--steps", "30",
                "--warmup", "5",
                "--out", os.path.join(out_dir, "single.jsonl"),
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "single-out.txt")

        # Try JAX variants (JAX might not be installed)
        print("=== JAX SINGLE ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _bench_script(),
                "--device", "cuda",
                "--variants", "jax-split", "jax-stacked",
                "--steps", "10",
                "--warmup", "3",
                "--out", os.path.join(out_dir, "single.jsonl"),
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "jax-single-out.txt")

        # 3. Multi-run (many runs in one process)
        print("=== MULTI ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _bench_script(),
                "--device", "cuda",
                "--variants", "torch-multi",
                "--runs", "1", "2", "4", "8", "16", "32", "64",
                "--steps", "10",
                "--warmup", "3",
                "--out", os.path.join(out_dir, "multi.jsonl"),
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "multi-out.txt")

        # Try JAX multi
        print("=== JAX MULTI ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _bench_script(),
                "--device", "cuda",
                "--variants", "jax-multi",
                "--runs", "1", "2", "4", "8", "16", "32",
                "--steps", "10",
                "--warmup", "3",
                "--out", os.path.join(out_dir, "multi.jsonl"),
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "jax-multi-out.txt")

        # 4. Separate processes sharing the GPU (the real DiasterRewardModel)
        print("=== SHARE ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _share_script(),
                "--processes", "1", "2", "4", "8",
                "--score-steps", "20",
                "--step-steps", "100",
                "--timeout", "1200",
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "share-nomps.jsonl")

        # 5. Summary
        print("=== SUMMARY ===", flush=True)
        result = subprocess.run(
            [
                sys.executable,
                _summarize_script(),
                out_dir,
            ],
            capture_output=True,
            text=True,
            cwd=_code_dir(),
        )
        _save_and_print(result, out_dir, "summary-out.txt")

        # Print summary
        summary_path = os.path.join(out_dir, "summary.md")
        if os.path.exists(summary_path):
            with open(summary_path) as handle:
                print(handle.read(), flush=True)

        # Collect all outputs
        outputs = {}
        for name in os.listdir(out_dir):
            path = os.path.join(out_dir, name)
            if os.path.isfile(path):
                with open(path) as handle:
                    outputs[name] = handle.read()
        return outputs

    result = ray.get(run_on_gpu.remote())
    print("\n=== ALL FILES ===", flush=True)
    for name, content in sorted(result.items()):
        print(f"\n--- {name} ---", flush=True)
        print(content, flush=True)


def _code_dir() -> str:
    """Find the working directory where the scripts are."""
    # In a Ray job, the working_dir is extracted to a temp folder
    for candidate in [
        os.getcwd(),
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    ]:
        if os.path.exists(os.path.join(candidate, "bin", "py", "perf")):
            return candidate
    return os.getcwd()


def _bench_script() -> str:
    return os.path.join(_code_dir(), "bin", "py", "perf", "gru_bench.py")


def _share_script() -> str:
    return os.path.join(_code_dir(), "bin", "py", "perf", "gpu_share.py")


def _summarize_script() -> str:
    return os.path.join(_code_dir(), "bin", "py", "perf", "summarize_gpu.py")


def _has_module(name: str) -> bool:
    import importlib

    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


def _save_and_print(
    result: subprocess.CompletedProcess, out_dir: str, name: str
) -> None:
    combined = result.stdout + ("\n" + result.stderr if result.stderr else "")
    with open(os.path.join(out_dir, name), "w") as handle:
        handle.write(combined)
    print(combined, flush=True)
    if result.returncode:
        print(f"WARNING: {name} exited with code {result.returncode}", flush=True)


if __name__ == "__main__":
    main()
