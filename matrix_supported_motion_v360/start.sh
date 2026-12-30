#!/bin/bash
# Detached single-device queue. Launch in this directory with bash start.sh.
set -eo pipefail
umask 077
exec 9>>run.lock
flock -n 9
test "$(findmnt -n -o TARGET -T .)" = /data
root="$(cd ../.. && pwd)"
source "$root/env.sh"
set -u
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export JOB=run DEVICE="$(cat device)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8192
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1
test -r ../transfer_matrix_v169/data/train
test -r ../transfer_matrix_v169/resources/weights.safetensors
test -r "$BASE/cache/hub/checkpoints/resnet18-f37072fd.pth"
test -r ../transfer_matrix_v169/data/domains.npy
test -r ../transfer_matrix_v169/data/partition.csv
ulimit -c 0
ulimit -f 65536
prev=../matrix_path_response_v359
test "$(cat "$prev/run.exit")" = 0
test "$(find "$prev/results" -name 'run-*.json' | wc -l)" = 24
test -f start.epoch || cat "$prev/start.epoch" > start.epoch
echo $$ > run.pid
echo running > run.exit
trap 'echo $? > run.exit' EXIT
date -u
echo "device $DEVICE $CUDA_VISIBLE_DEVICES"
remaining=$(( $(cat start.epoch) + 21600 - 90 - $(date +%s) ))
(( remaining > 0 ))
# Keep the worker in the timeout process group so a watchdog failure cannot orphan it.
nice -n 12 timeout -k 15s "$remaining" python -B -u guard.py &
child=$!
echo "$child" > timer.pid
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
wait "$child"
date -u
