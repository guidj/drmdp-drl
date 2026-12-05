#!/bin/bash
set -xe

# Create the GPU benchmark cluster in su-ds-research: the paloma namespace of
# bin/sh/env.sh denies the current account, while this namespace provisions
# spot GPU workers (the content-dl-clf admission path).
NAMESPACE=su-ds-research
GKE_CLUSTER=ml-compute-2
CLUSTER_NAME=$USER-gpu-bench

hendrix compute --namespace $NAMESPACE create cluster $CLUSTER_NAME \
  -gc $GKE_CLUSTER \
  -y \
  --config benchmark-gpu.yaml
