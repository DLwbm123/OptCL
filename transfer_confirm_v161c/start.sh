#!/bin/bash
set -eu
umask 077
case "$MODE" in train|check) ;; *) exit 2;; esac
case "$LANE" in 0|1|2|3) ;; *) exit 2;; esac
slot=$MODE-$LANE
result=$slot.txt
exec 9>"$slot.lock"
flock -n 9 || exit 1
test "$(findmnt -n -o TARGET -T .)" = /data
root="$(cd ../.. && pwd)"
source "$root/env.sh"
export PATH="$root/envs/g6/bin:$PATH"
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 5 --query-gpu=uuid --format=csv,noheader)"
test "$(nvidia-smi -i 5 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 32768
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
ulimit -f 350000
if ! test -f start_epoch; then (set -C; date +%s > start_epoch) || test -s start_epoch; fi
limit=$(($(cat start_epoch)+21600))
if test -s ../transfer_reserve_v161/start_epoch;then
  cap=$(($(cat ../transfer_reserve_v161/start_epoch)+85000))
  if ((cap<limit));then limit=$cap;fi
fi
remaining=$((limit-$(date +%s)))
test "$remaining" -gt 20
test -s external.py && test -r data/train && test -r resources/weights.safetensors && test -s lock.json
test "$(du -s --block-size=1 .|cut -f1)" -lt 1500000000
trap 'echo "$?" > "$result"' EXIT
timeout -k 15 "$(( remaining-15 ))" python -u "$MODE.py"
