#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh

if [ -z "$1" ]; then
    echo "Pass num-cpus as an argument."
    exit 1
fi

NUM_CPUS=$1

echo "Rescaling $RAY_CLUSTER_NAME to $NUM_CPUS"
hendrix compute scale cluster $HENDRIX_FLAGS -r $NUM_CPUS -n $RAY_NAMESPACE $RAY_CLUSTER_NAME