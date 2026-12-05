#!/usr/bin/env bash
# Run by hand on a Linux machine with an NVIDIA GPU, from the repository root:
#   bash bin/sh/perf/run-gpu.sh
# Results go to ./perf-results-<host>/ . Send that folder back.
set -euo pipefail
OUT="${OUT:-$PWD/perf-results-$(hostname)}"
mkdir -p "$OUT"
# Write summary.md on exit, even if a later step fails part-way.
trap '$PY bin/py/perf/summarize_gpu.py "$OUT" || true' EXIT
PY="${PY:-python}"
# JAX would otherwise reserve 75% of GPU memory at start-up.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Return freed blocks to the GPU sooner, which lowers peak use per process.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# 0. Environment. JAX with CUDA is optional: pip install -U "jax[cuda12]"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA torch'; print(torch.__version__, torch.cuda.get_device_name(0))"

# 1. Every variant computes the same loss and gradients (relative diff < 1e-3)
$PY bin/py/perf/gru_bench.py --device cuda --check | tee "$OUT/check.jsonl"

# 2a. One run: seconds per score step for each implementation
$PY bin/py/perf/gru_bench.py --device cuda \
  --variants torch-split torch-stacked torch-compile jax-split jax-stacked \
  --steps 30 --warmup 5 --out "$OUT/single.jsonl"

# 2b(i). Many runs in ONE process, one model per run, batched on the GPU
$PY bin/py/perf/gru_bench.py --device cuda --variants torch-multi jax-multi \
  --runs 1 2 4 8 16 32 64 --steps 10 --warmup 3 --out "$OUT/multi.jsonl"

# 2b(ii). Many separate training processes sharing the GPU (the real
# DiasterRewardModel, as the campaign runs it). First without MPS ...
$PY bin/py/perf/gpu_share.py --processes 1 2 4 8 13 16 | tee "$OUT/share-nomps.jsonl"

# ... then with NVIDIA MPS, which lets kernels from different processes run
# at the same time. Needs permission to start the MPS daemon; skipped if absent.
#
# IMPORTANT: no process may touch CUDA before MPS starts, or its context
# bypasses MPS and later calls get CUDA_ERROR_INVALID_CONTEXT. We start MPS
# fresh here and stop it afterwards. If a process OOM's, the shared context
# is corrupted for the remaining processes; gpu_share.py's OOM handling
# catches this per group and reports it.
if command -v nvidia-cuda-mps-control >/dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY="$OUT/mps-pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps-log"
  rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  # Kill any leftover daemon from a previous run so the new one owns the GPU.
  echo quit | nvidia-cuda-mps-control 2>/dev/null || true
  sleep 1
  if nvidia-cuda-mps-control -d 2>"$CUDA_MPS_LOG_DIRECTORY/daemon-start.log"; then
    echo "MPS daemon started (log: $CUDA_MPS_LOG_DIRECTORY)" | tee -a "$OUT/share-mps.jsonl"
    $PY bin/py/perf/gpu_share.py --processes 1 2 4 8 13 16 | tee -a "$OUT/share-mps.jsonl"
    echo quit | nvidia-cuda-mps-control 2>/dev/null || true
  else
    echo '{"mps": "daemon failed to start", "log": "'"$CUDA_MPS_LOG_DIRECTORY/daemon-start.log"'"}' | tee "$OUT/share-mps.jsonl"
    cat "$CUDA_MPS_LOG_DIRECTORY/daemon-start.log" 2>/dev/null || true
  fi
fi
echo "done: $OUT (summary: $OUT/summary.md)"
