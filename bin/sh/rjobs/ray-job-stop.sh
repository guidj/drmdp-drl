#!/bin/bash
set -xe

DIR=$(dirname $0)
source $DIR/../env.sh

JOB_ID=$1
ray job stop $JOB_ID --address $CLUSTER_URI
