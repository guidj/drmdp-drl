#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh

hendrix compute --namespace $RAY_NAMESPACE create cluster $RAY_CLUSTER_NAME \
  $HENDRIX_FLAGS \
  --config $DIR/../../../.hendrix/config/cluster/cluster.yaml
