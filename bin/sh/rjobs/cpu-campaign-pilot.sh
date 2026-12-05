#!/bin/bash
set -xe

# Submit the campaign pilot (HalfCheetah Diaster run 0, 67000 steps) to the
# CPU campaign cluster. The pilot's episode log carries reward_model
# update_seconds, from which the mature Diaster rate and the batch
# ttl_hours decision follow (agents/plans/2026-12-04-cpu-campaign-launch-prep.md).
#
# Usage: cpu-campaign-pilot.sh

DIR=$(dirname $0)
source $DIR/../env.sh
PARENT_DIR=$DIR/../../..
BASE=drmdp
CAMPAIGN=cpu-campaign

TIMESTAMP=`date +%s`
OUTPUT_DIR=$GCS_PREFIX/$BASE/control/drl-experiments/$CAMPAIGN/pilot-$TIMESTAMP

ray job submit \
    --address=$CLUSTER_URI \
    --submission-id drmdp-cpu-pilot-$TIMESTAMP \
    --working-dir=$PARENT_DIR \
    --runtime-env-json='{"py_modules":["src/drmdp"], "pip": "pip/ray-env-requirements.txt", "excludes": [".git", ".tox", ".venv", "output", "downloads", "papers", "agents", "figures", "notebooks", "docs", "tests", "bin", "build", "cobertura", "htmlcov", "test-results", "pg", ".claude", ".hendrix", ".ruff_cache", ".pytest_cache", ".mypy_cache"], "env_vars": {"PIP_INDEX_URL": "https://pypi.org/simple", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}}' \
    -- \
    python src/$BASE/control/runner.py \
        --config-file specs/control-cpu-pilot.json \
        --mode ray \
        --ray-address auto \
        --num-runs 1 \
        --output-dir $OUTPUT_DIR

echo "Pilot output: $OUTPUT_DIR"
echo "Follow: ray job logs drmdp-cpu-pilot-$TIMESTAMP --follow --address=$CLUSTER_URI"
