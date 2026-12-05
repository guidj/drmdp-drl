set +xe

export RAY_CLUSTER_NAME=$USER-cluster
export RAY_NAMESPACE=su-ds-research
export CLUSTER_URI=http://10.169.1.87:8265
export GCS_PREFIX=gs://test-su-ds-research-ml-helloworldjob-train-model-storage
export HENDRIX_FLAGS="-gc ml-compute-1"

# Ray config
export RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.5
# export RAY_DATA_PUSH_BASED_SHUFFLE=1
export RAY_DATA_DEFAULT_SHUFFLE_STRATEGY="sort_shuffle_push_based"
