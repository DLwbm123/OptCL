#!/bin/bash
# One-time handoff for a second block staged after the first launcher started.
# No polling or recurring trigger. The original clock and lock still apply.
set -euo pipefail
umask 077
remain=$(( $(cat start.epoch) + 43200 - 180 - $(date +%s) ))
(( remain > 0 ))
exec 8>>run.lock
flock -w "$remain" 8
test "$(cat run.exit)" = 0
for row in {0..11}; do test -s "results/run-$row.json"; done
(
  cd ../matrix_domain_allocation_v358
  test -s protocol_zh.md
  test -s plan.json
  test -s study.py
  test -s optimizer.py
  test ! -e ready
  : > ready
)
exec 8>&-
exec bash start.sh
