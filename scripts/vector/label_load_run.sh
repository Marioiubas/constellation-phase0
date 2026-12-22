#!/bin/bash
# Runner for results_runtime/label_load_m4/PROTOCOL.md (pre-registered).
# Order A B C D D C B A; one mesh-capabilities export per slot; load
# generators start 15 s before each export and are always killed on exit.
# Usage: bash scripts/vector/label_load_run.sh   (from the repository root)
set -u
OUT=results_runtime/label_load_m4
BIN=./target/release/constellation
ORDER="A B C D D C B A"
GEN_PIDS=""

stop_load() {
  # Kill each generator, then any child it left (the GPU loop's bench), so nothing respawns.
  for p in $GEN_PIDS; do
    kids=$(pgrep -P "$p" 2>/dev/null)
    kill "$p" 2>/dev/null
    [ -n "$kids" ] && kill $kids 2>/dev/null
  done
  wait 2>/dev/null
  GEN_PIDS=""
}
trap stop_load EXIT
# Stop the whole run: carrying on would record an unloaded slot as loaded.
trap 'exit 130' INT TERM
fail=0

cond() {
  echo "== $1 $(date '+%H:%M:%S') load: $(sysctl -n vm.loadavg)"
  ps -Ao pcpu,comm -r | head -8 | sed -E 's|/[^ ]*/||'
}

start_cpu() {
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    yes > /dev/null & GEN_PIDS="$GEN_PIDS $!"
  done
}
start_gpu() {
  ( while true; do
      "$BIN" --backends metal bench --no-calibrate --heat-ms 0 --ops matmul \
        --matrix 1024 --repeats 200 > /dev/null 2>&1
    done ) & GEN_PIDS="$GEN_PIDS $!"
}

mkdir -p "$OUT"
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
slot=0
for c in $ORDER; do
  slot=$((slot + 1))
  if [ $slot -le 4 ]; then round=1; else round=2; fi
  tag="${c}${round}"
  log="$OUT/run_${tag}.log"
  { echo "slot $slot condition $c round $round"; echo "binary sha256 $(cat "$OUT/binary.sha256")"; } > "$log"
  case $c in
    B) start_cpu ;;
    C) start_gpu ;;
    D) start_cpu; start_gpu ;;
  esac
  [ "$c" != A ] && sleep 15
  cond start >> "$log"
  "$BIN" mesh-capabilities --out "$OUT/export_${tag}.json" --source-commit 54047c3 >> "$log" 2>&1
  rc=$?
  echo "exit $rc" >> "$log"
  [ $rc -eq 0 ] || fail=1
  cond end >> "$log"
  stop_load
  sleep 60
done
[ $fail -eq 0 ] || { echo "LABEL_LOAD_INCOMPLETE: a slot failed, see $OUT/run_*.log"; exit 1; }
echo LABEL_LOAD_DONE
