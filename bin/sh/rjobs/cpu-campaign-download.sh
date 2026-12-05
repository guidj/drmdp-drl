#!/bin/bash
set -xe

# Copy campaign outputs from gs:// to the local convention
# ~/fs/drmdp/control/drl-experiments/.
#
# Usage: cpu-campaign-download.sh <output-dir>
#   <output-dir> is the GCS path printed by cpu-campaign-pilot.sh or
#   cpu-campaign-batch.sh, e.g.
#   gs://<bucket>/drmdp/control/drl-experiments/cpu-campaign/batch-1764700000

DIR=$(dirname $0)
BASE=drmdp
LOCAL_ROOT=$HOME/fs/$BASE/control/drl-experiments

OUTPUT_DIR=$1
if [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: cpu-campaign-download.sh <output-dir>"
    exit 1
fi

LOCAL_DIR=$LOCAL_ROOT/`basename $OUTPUT_DIR`
mkdir -p $LOCAL_DIR
gsutil -m rsync -r $OUTPUT_DIR/ $LOCAL_DIR/

echo "Results at $LOCAL_DIR"
ls -lh $LOCAL_DIR
