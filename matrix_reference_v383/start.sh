#!/bin/bash
# Start from this working directory after activating the environment.
set -euo pipefail
umask 077
exec 9>>run.lock
flock -n 9
export BASE="$(cd ../pacs_gate_v16 && pwd)"
export JOB=run DEVICE="$(cat device)"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$DEVICE" --query-gpu=uuid --format=csv,noheader)"
test -n "$CUDA_VISIBLE_DEVICES"
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8192
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p cache/tmp results
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache" TORCH_HOME="$BASE/cache" TMPDIR="$PWD/cache/tmp"
export CUDA_CACHE_PATH="$PWD/cache/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" TRITON_CACHE_DIR="$PWD/cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=1
test -r ../visual_benchmark_v170/data/index.json
test -r ../matrix_independent_v380/data/index.json
test -f start.epoch
test -r solver.py
test -r ../matrix_stream_v382/flow.py
test -r ../matrix_independent_v380/check.py
test "$(cat ../matrix_independent_v380/run.exit)" = 0
test -r ../visual_benchmark_v170/source/domain_il_pacs/train.py
test -r "$BASE/cache/hub/checkpoints/resnet18-f37072fd.pth"
test -r ../matrix_balanced_v375/response_adam.py
ulimit -c 0
ulimit -f 262144
echo $$ > run.pid
echo running > run.exit
trap 'echo $? > run.exit' EXIT
date -u
remaining=$(( $(cat start.epoch) + 32400 - 90 - $(date +%s) ))
(( remaining > 0 ))
nice -n 12 timeout -k 15s "$remaining" python -B -u guard.py &
child=$!
echo "$child" > timer.pid
trap 'kill -TERM "$child" 2>/dev/null || true' TERM INT
wait "$child"
date -u
