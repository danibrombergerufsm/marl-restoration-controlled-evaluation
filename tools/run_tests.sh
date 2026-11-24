#!/bin/sh
# Runs the seven automated test suites and prints one summary line per suite.
# Takes about 10-15 minutes on a laptop CPU. Exits with a non-zero code if any suite fails.
cd "$(dirname "$0")/.."
export MAPPO_OBS_FAILURES=1
status=0
log=$(mktemp)
for f in tests/test_*.py; do
  echo "== $f"
  if python3 "$f" > "$log" 2>&1; then
    grep -E "PASSED|CHECKS|tests ok|^OK" "$log" | tail -1
  else
    echo "FAILED (exit code $?); last lines:"
    tail -5 "$log"
    status=1
  fi
done
rm -f "$log"
exit $status
