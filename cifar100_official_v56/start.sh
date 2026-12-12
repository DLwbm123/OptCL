#!/bin/bash
set -eu
exec 9>active.lock
flock -n 9 || exit 1
root="$(cd ../.. && pwd)"
source "$root/env.sh"
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="$BASE/cache" XDG_CACHE_HOME="$BASE/cache" TMPDIR="$PWD"
export TORCHINDUCTOR_CACHE_DIR="$BASE/cache/inductor" TRITON_CACHE_DIR="$BASE/cache/triton"
ulimit -f 100000
trap 'echo "$?" > exit.txt' EXIT
test -f start_epoch || date +%s > start_epoch
remaining=$((85700 - $(date +%s) + $(cat start_epoch)))
if test -f end_epoch; then
  budget=$(($(cat end_epoch) - $(date +%s)))
  if test "$budget" -lt "$remaining"; then remaining=$budget; fi
fi
test "$remaining" -gt 0
test -r data/train && test -r data/test && test -s lock.json || exit 2
timeout -k 20 "$remaining" python -u run.py
