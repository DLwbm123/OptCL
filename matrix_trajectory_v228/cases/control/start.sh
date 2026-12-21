#!/bin/bash
set -eo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
exec 9>>run.lock
flock -n 9
test ! -e results/run-0.json
project="$(cd ../../.. && pwd)"
root="$(cd "$project/.." && pwd)"
source "$root/env.sh"
set -u
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd "$project/pacs_gate_v16" && pwd)"
export JOB=run WAVE=1 LANE=1 DEVICE=7
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 16000
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
test -r "$project"/visual_benchmark_v170/data/cifar-10-batches-py/data_batch_5
ulimit -c 0
ulimit -f 51200
healthy() {
    local used free
    used=$(du -s --block-size=1 . | cut -f1) || return 1
    free=$(df -B1 --output=avail . | tail -1) || return 1
    (( used < 1000000000 && free > 50000000000 ))
}
healthy
test -f start.epoch || date +%s > start.epoch
remaining=$(( $(cat start.epoch) + 86400 - 120 - $(date +%s) ))
(( remaining > 0 ))
echo $$ > run.pid
echo running > run.exit
trap 'echo $? > run.exit' EXIT
date -u
echo "device $DEVICE $CUDA_VISIBLE_DEVICES remaining $remaining"
timeout -k 15s "$remaining" python -B -u study.py &
child=$!
echo "$child" > timer.pid
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
while kill -0 "$child" 2>/dev/null; do
    if ! healthy; then
        echo "disk guard"
        kill -TERM "$child" || true
        break
    fi
    sleep 10
done
wait "$child"
test -s results/run-0.json
date -u
