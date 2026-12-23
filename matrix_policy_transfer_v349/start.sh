#!/bin/bash
set -eo pipefail
umask 077
exec 9>>run.lock
flock -n 9
test "$(findmnt -n -o TARGET -T .)" = /data
root="$(cd ../.. && pwd)"
source "$root/env.sh"
set -u
export PATH="$root/envs/g6/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" PIP_CACHE_DIR="$PWD/cache/pip"
export CUDA_CACHE_PATH="$PWD/cache/cuda" WARP_CACHE_PATH="$PWD/cache/warpc" TORCH_HOME="$PWD/cache/torch"
export TRITON_CACHE_DIR="$PWD/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/packages" CUBLAS_WORKSPACE_CONFIG=:4096:8
export DEVICE=4
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 16384
test -r lib/model.xml
test -r lib/optimizer.py
mkdir -p home tmp cache artifacts results
ulimit -c 0
ulimit -f 524288
test -r init.time || date +%s > init.time
echo $$ > run.pid
status=run.exit
if [ "$JOB" = "verify" ];then status=check.exit;fi
echo running > "$status"
trap 'echo $? > "$status"' EXIT
remain=$(( $(cat init.time) + 28800 - 90 - $(date +%s) ))
((remain > 0))
date -u
if [ "$JOB" = "probe" ];then
  entry=check.py
  if (( remain>900 ));then remain=900; fi
else
  entry=study.py
  if [ "$JOB" = "verify" ] && ((remain>300));then remain=300;fi
fi
echo "device $DEVICE permitted seconds $remain"
timeout -k 10s "$remain" python -B -u "$entry" &
p=$!; echo "$p" > timer.pid
trap 'kill -TERM "$p" 2>/dev/null || true' INT TERM
wait "$p"
date -u
