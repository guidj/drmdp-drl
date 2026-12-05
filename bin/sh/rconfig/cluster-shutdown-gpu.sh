#!/bin/bash
set -xe

NAMESPACE=su-ds-research
CLUSTER_NAME=$USER-gpu-bench

hendrix compute -gc ml-compute-2 \
    --namespace $NAMESPACE \
    delete cluster $CLUSTER_NAME
