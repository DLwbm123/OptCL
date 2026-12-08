#!/bin/bash
set -eu
source /data/bmw/env.sh
export PATH=/data/bmw/envs/g6/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TORCH_HOME="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/cache"
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)
ulimit -f 4000000
exec 9>active.lock
flock -n 9 || exit 1
trap 'echo "$?" > exit.txt' EXIT
while [[ ! -f cache/pixels.npy ]]; do
 test -e prep-failed && exit 1
 sleep 5
done
test -e gate_epoch || date +%s > gate_epoch
remaining=$(( 85700 - $(date +%s) + $(cat gate_epoch) ))
test "$remaining" -gt 0
timeout -k 20 "$remaining" python -u driver.py
if python -c 'import json,sys;sys.exit(not json.load(open("results/gate.json"))["passed"])'; then
 test -e table_epoch || date +%s > table_epoch
 remaining=$((85700 - $(date +%s) + $(cat table_epoch)))
 test "$remaining" -gt 0
 timeout -k 20 "$remaining" python -u driver.py table
fi
