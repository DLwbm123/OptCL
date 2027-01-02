#!/bin/bash
set -eo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
exec 9>>probe.lock
flock -n 9
root="$(cd ../.. && pwd)"
source "$root/env.sh"
set -u
export PATH="$root/envs/g6/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 57000
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda-p" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/graph-p" TRITON_CACHE_DIR="$PWD/cache/compile-p"
export TORCHINDUCTOR_COMPILE_THREADS=1
ulimit -c 0
ulimit -f 50000
echo $$ > probe.pid
echo running > probe.exit
trap 'echo $? > probe.exit' EXIT
date -u
remaining=$(( $(cat start.epoch) + 86400 - 150 - $(date +%s) ))
(( remaining > 0 ))
if (( remaining > 900 )); then remaining=900; fi
nice -n 12 timeout -k 12s "$remaining" python -B -u probe.py &
child=$!
echo "$child" > timer-p.pid
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
sleep .8
ps -ww -p "$$,$child" --ppid "$child" -o pid,ppid,args || true
wait "$child"
date -u
