#!/bin/bash
set -eu
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
root="$(cd ../.. && pwd)"
source "$root/env.sh"
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8000
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
ulimit -f 4100
test -r ../transfer_matrix_v169/data/train && test -r ../transfer_matrix_v169/data/domains.npy && test -r ../transfer_matrix_v169/resources/weights.safetensors
test -r "$BASE/cache/hub/checkpoints/resnet18-f37072fd.pth"
exec python -B -u guard.py
