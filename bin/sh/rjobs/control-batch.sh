#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh
PARENT_DIR=$DIR/../../..
BASE=drmdp

if [ -z "$1" ]; then
    TIMESTAMP=`date +%s`
    echo "Run job mode"
else
    echo "Timestamp is set to ${1}"; 
    TIMESTAMP=$1
    echo "Download mode"
fi

OUTPUT_DIR=$GCS_PREFIX/$BASE/control/drl-experiments/$TIMESTAMP

if [ -z "$1" ]; then
    ray job submit \
    --address=$CLUSTER_URI \
    --working-dir=$PARENT_DIR \
    --runtime-env-json='{"py_modules":["src/drmdp"], "pip": "pip/ray-env-requirements.txt", "excludes": [".git", ".tox", ".venv", "output", "downloads", "papers", "agents", "figures", "notebooks", "docs", "tests", "bin", "build", "cobertura", "htmlcov", "test-results", "pg", ".claude", ".hendrix", ".ruff_cache", ".pytest_cache", ".mypy_cache"]}' \
    -- \
    python src/$BASE/control/runner.py \
        --config-file specs/control-batch.json \
        --mode ray \
        --num-runs 5 \
        --update-every-n-steps 500 \
        --output-dir $OUTPUT_DIR
fi

mkdir -p $HOME/fs/$BASE/control/drl-experiments/$TIMESTAMP
gcloud storage cp -R $OUTPUT_DIR $HOME/fs/$BASE/control/drl-experiments/
