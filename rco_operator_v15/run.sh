#!/bin/bash
set -eu
. /data/bmw/env.sh
export PATH=/data/bmw/envs/g6/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)
ulimit -f 800000
if [[ ! -e first_epoch ]]; then date +%s > first_epoch; fi
left=$(( 85500 - $(date +%s) + $(cat first_epoch) ))
test "$left" -gt 0
trap 'echo "$?" > "exit-$1.txt"' EXIT
timeout -k 20 "$left" python -u job.py "$1"
