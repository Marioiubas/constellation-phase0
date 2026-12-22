#!/bin/bash
# Runner for results_runtime/tracker_variants_m4/PROTOCOL.md (pre-registered).
# Order Aw Ab Bw Bb Bb Bw Ab Aw. Usage: bash scripts/vector/tracker_variants_run.sh
set -u
OUT=results_runtime/tracker_variants_m4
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
for cm in Aw Ab Bw Bb Bb Bw Ab Aw; do
  slot=$((slot + 1)); if [ $slot -le 4 ]; then r=1; else r=2; fi
  c=${cm:0:1}; m=${cm:1:1}; [ "$m" = w ] && mode=wall || mode=busy
  tag="${cm}${r}"; log="$OUT/run_${tag}.log"
  echo "slot $slot condition $c heat_mode $mode round $r" > "$log"
  if [ "$c" = B ]; then for _ in 1 2 3 4 5 6 7 8 9 10; do yes > /dev/null & GEN="$GEN $!"; done; sleep 10; fi
  cond start >> "$log"
  REPS=20 DEVICES=metal HEAT_MODE=$mode "$BIN" > "$OUT/raw_${tag}.jsonl" 2>> "$log"; rc=$?; echo "exit $rc" >> "$log"; [ $rc -eq 0 ] || fail=1
  cond end >> "$log"
  stop_load; sleep 60
done
[ $fail -eq 0 ] || { echo "TRACKER_VARIANTS_INCOMPLETE: a slot failed, see $OUT/run_*.log"; exit 1; }
echo TRACKER_VARIANTS_DONE
