#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh
PARENT_DIR=$DIR/../../..
BASE=drmdp
RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1

TIMESTAMP=`date +%s`
ray job submit \
    --address=$CLUSTER_URI \
    --working-dir=$PARENT_DIR \
    --runtime-env-json='{"py_modules":["src/drmdp"], "pip": "pip/ray-env-requirements.txt", "excludes": [".git"]}' \
    -- \
    python $PARENT_DIR/src/$BASE/dfdrl/est_o1.py \
        --min-delay 3 \
        --max-delay 5 \
        --buffer-num-steps=10000 \
        --train-epochs=1000 \
        --output-dir=$GCS_PREFIX/$BASE/workflows/dfdrl-rest/o1/$TIMESTAMP \
        --task-prefix $TIMESTAMP \
        --num-runs=5 \
        --log-episode-frequency=5 \
        --use-seed

mkdir -p $HOME/fs/$BASE/dfdrl-rest/o1/$TIMESTAMP
gsutil cp -R "$GCS_PREFIX/$BASE/workflows/dfdrl-rest/o1/$TIMESTAMP" $HOME/fs/$BASE/dfdrl-rest/o1/