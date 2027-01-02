#!/bin/bash
# LANE and DEVICE identify a pre-registered worker and a physical GPU.
set -euo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
test "$LANE" = 0 -o "$LANE" = 1
dir=.
if test "${NUMERIC_CHECK:-0}" = 1; then
    dir=check
    test -d "$dir"
fi
exec 9>>"$dir/run-$LANE.lock"
flock -n 9
export JOB=run
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 57000
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache/tmp results work
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$PWD/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda-$LANE" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/graph-$LANE" TRITON_CACHE_DIR="$PWD/cache/compile-$LANE"
export TORCHINDUCTOR_COMPILE_THREADS=1
test -f start.epoch
test -s weights/model.safetensors.index.json
test -r ../matrix_instruction_pair_v331/assets/ref.py
test -r ../matrix_balanced_v375/response_adam.py
ulimit -c 0
ulimit -f 8200000
echo $$ > "$dir/run-$LANE.pid"
echo running > "$dir/run-$LANE.exit"
trap 'echo $? > "$dir/run-$LANE.exit"' EXIT
date -u
remaining=$(( $(cat start.epoch) + 86400 - 100 - $(date +%s) ))
(( remaining > 0 ))
nice -n 12 timeout -k 15s "$remaining" python -B -u guard.py &
child=$!
echo "$child" > "$dir/timer-$LANE.pid"
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
wait "$child"
date -u
