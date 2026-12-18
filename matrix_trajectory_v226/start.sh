#!/bin/bash
set -eu
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
root="$(cd ../.. && pwd)"
source "$root/env.sh"
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 16000
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
test -r ../visual_benchmark_v170/data/cifar-10-batches-py/data_batch_5
ulimit -f 12000
test -r ../visual_benchmark_v170/data/cifar-100-python/train
if [ "$JOB" = "check" ]; then
    exec timeout 180 python -B -u check.py
fi
exec python -B -u guard.py
