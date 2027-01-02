#!/bin/bash
set -euo pipefail
umask 077
test "$(findmnt -n -o TARGET -T .)" = /data
exec 9>>transfer.lock
flock -n 9
ulimit -c 0
echo $$ > transfer.pid
echo running > transfer.exit
trap 'echo $? > transfer.exit' EXIT
date -u
nice -n 12 timeout -k 10s 10800 python3 -B -u download.py &
pid=$!
sleep .25
ps -ww -o pid,ppid,args -p "$$,$pid" --ppid "$pid" || true
wait "$pid"
date -u
