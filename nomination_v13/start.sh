#!/bin/bash
set -eu
. /data/bmw/env.sh
export PATH=/data/bmw/envs/g6/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -f 100000
trap 'echo "$?" > exit.txt' EXIT
pids=()
for i in 0 1; do
    uuid=$(nvidia-smi -i "$((6+i))" --query-gpu=uuid --format=csv,noheader)
    mkdir -p "part$i/results"
    ln -s ../src/nomination_v13/run_pair.py "part$i/job.py"
    (cd "part$i/results" && CUDA_VISIBLE_DEVICES="$uuid" RUN_PART="$i" exec python -u ../job.py) >"part$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
exit "$status"
