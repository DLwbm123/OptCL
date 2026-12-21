#!/bin/bash
set -eo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
exec 9>>run.lock
flock -n 9
root="$(cd ../.. && pwd)"
source "$root/env.sh"
set -u
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export JOB=run DEVICE=7
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 16000
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
test -r ../transfer_matrix_v169/data/train
test -r ../transfer_matrix_v169/resources/weights.safetensors
test -r "$BASE/cache/hub/checkpoints/resnet18-f37072fd.pth"
ulimit -c 0
ulimit -f 51200
test -f start.epoch || date +%s > start.epoch
echo $$ > run.pid
echo running > run.exit
trap 'echo $? > run.exit' EXIT
date -u
echo "device $DEVICE $CUDA_VISIBLE_DEVICES"
remaining=$(( $(cat start.epoch) + 86400 - 120 - $(date +%s) ))
(( remaining > 0 ))
timeout -k 15s "$remaining" python -B -u guard.py &
child=$!
echo "$child" > timer.pid
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
wait "$child"
date -u
