#!/bin/bash
# Runner for results_runtime/gap_probe_m4/PROTOCOL.md (pre-registered). Order A B B A.
# Usage: bash scripts/vector/gap_probe_run.sh   (from the repository root)
set -u
OUT=results_runtime/gap_probe_m4
BIN=./target/release/examples/gap_probe
GEN=""
stop_load() { for p in $GEN; do kill "$p" 2>/dev/null; done; wait 2>/dev/null; GEN=""; }
trap stop_load EXIT
# Stop the whole run: carrying on would record an unloaded slot as loaded.
trap 'exit 130' INT TERM
fail=0
cond() { echo "== $1 $(date '+%H:%M:%S') load: $(sysctl -n vm.loadavg)"; ps -Ao pcpu,comm -r | head -8 | sed -E 's|/[^ ]*/||'; }
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
slot=0
for c in A B B A; do
  slot=$((slot + 1)); if [ $slot -le 2 ]; then r=1; else r=2; fi
  tag="${c}${r}"; log="$OUT/run_${tag}.log"
  echo "slot $slot condition $c round $r" > "$log"
  if [ "$c" = B ]; then for _ in 1 2 3 4 5 6 7 8 9 10; do yes > /dev/null & GEN="$GEN $!"; done; sleep 10; fi
  cond start >> "$log"
  REPS=30 "$BIN" > "$OUT/raw_${tag}.jsonl" 2>> "$log"; rc=$?; echo "exit $rc" >> "$log"; [ $rc -eq 0 ] || fail=1
  cond end >> "$log"
  stop_load; sleep 60
done
[ $fail -eq 0 ] || { echo "GAP_PROBE_INCOMPLETE: a slot failed, see $OUT/run_*.log"; exit 1; }
echo GAP_PROBE_DONE
