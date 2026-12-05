#!/bin/bash
set -xe

# Submit the device benchmark to the GPU benchmark cluster.
# Usage: benchmark-gpu.sh <ray-dashboard-uri-of-the-gpu-cluster> [num-steps]
DIR=$(dirname $0)
PARENT_DIR=$DIR/../../..

CLUSTER_URI_GPU=$1
NUM_STEPS=${2:-20000}

ray job submit \
    --address=$CLUSTER_URI_GPU \
    --working-dir=$PARENT_DIR \
    --runtime-env-json='{"py_modules":["src/drmdp"], "pip": "pip/ray-env-requirements.txt", "excludes": [".git", "papers/reference-code"]}' \
    -- \
    python bin/py/rjobs/benchmark_gpu.py --num-steps $NUM_STEPS
