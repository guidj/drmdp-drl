#!/bin/bash
set -xe

# Submit the 220-run control batch (4 environments x 11 arms x 5 runs,
# 1 CPU per run) to the CPU campaign cluster. Returns immediately; follow the
# job with `ray job logs <submission-id> --follow --address=<dashboard-uri>`.
# Decide ttl_hours against the pilot's projected Diaster duration first
# (agents/plans/2026-12-04-cpu-campaign-launch-prep.md).
#
# Usage: cpu-campaign-batch.sh

DIR=$(dirname $0)
source $DIR/../env.sh
PARENT_DIR=$DIR/../../..
BASE=drmdp
CAMPAIGN=cpu-campaign

TIMESTAMP=`date +%s`
OUTPUT_DIR=$GCS_PREFIX/$BASE/control/drl-experiments/$CAMPAIGN/batch-$TIMESTAMP

ray job submit \
    --address=$CLUSTER_URI \
    --submission-id drmdp-cpu-batch-$TIMESTAMP \
    --working-dir=$PARENT_DIR \
    --runtime-env-json='{"py_modules":["src/drmdp"], "pip": "pip/ray-env-requirements.txt", "excludes": [".git", ".tox", ".venv", "output", "downloads", "papers", "agents", "figures", "notebooks", "docs", "tests", "bin", "build", "cobertura", "htmlcov", "test-results", "pg", ".claude", ".hendrix", ".ruff_cache", ".pytest_cache", ".mypy_cache"], "env_vars": {"PIP_INDEX_URL": "https://pypi.org/simple", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}}' \
    --no-wait \
    -- \
    python src/$BASE/control/runner.py \
        --config-file specs/control-batch.json \
        --mode ray \
        --ray-address auto \
        --num-runs 5 \
        --output-dir $OUTPUT_DIR

echo "Batch output: $OUTPUT_DIR"
echo "Follow: ray job logs drmdp-cpu-batch-$TIMESTAMP --follow --address=$CLUSTER_URI"
