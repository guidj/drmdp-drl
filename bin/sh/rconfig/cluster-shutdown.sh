#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh

hendrix compute $HENDRIX_FLAGS \
    --namespace $RAY_NAMESPACE \
    delete cluster $RAY_CLUSTER_NAME
