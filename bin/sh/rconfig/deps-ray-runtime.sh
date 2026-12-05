#!/bin/bash
set -xe

DIR=$(dirname $0)
PARENT_DIR=$DIR/../../..

uv export \
    --locked \
    --no-editable \
    --no-emit-project \
    --no-hashes \
    --prune "ray" \
    -o ${PARENT_DIR}/pip/ray-env-requirements.txt
