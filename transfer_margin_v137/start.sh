#!/bin/bash
set -eu
case "$MODE" in
    plan|judge|check) ;;
    *) exit 2 ;;
esac
export PYTHONPATH="$PWD/../transfer_guard_v136"
source ../transfer_guard_v136/start.sh
