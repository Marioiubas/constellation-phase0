#!/bin/bash
# Runner for the rerun of results_runtime/tracker_variants_m4 (PROTOCOL.md as
# amended by AMENDMENT_1.md). The first run used the version in 8d154a2.
# Order Aw Ab Bw Bb Bb Bw Ab Aw. Usage: bash scripts/vector/tracker_variants_run.sh
# Exit: 0 complete and valid, 1 invalid or failed attempt, 2 refused to start,
# 130 interrupted. Every attempt keeps its own directory.
set -u
export LC_ALL=C
BASE=results_runtime/tracker_variants_m4
BIN=./target/release/examples/gap_probe
MAX_LOAD=4        # gate: 1-minute load average
MAX_PROC=50       # gate and in-run: % CPU of one process not ours
MAX_SUM=150       # gate and in-run: % CPU of all processes not ours
SETTLE=180        # idle after every slot, s
GATE_POLL=15
GATE_WAIT=1200    # longest wait for a quiet machine before a slot, s
RUN_POLL=5
MAX_ATTEMPTS=3

GEN=""; PROBE=""; AWAKE=""; OUT=""
stop_load() { for p in $GEN; do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done; GEN=""; }
stop_probe() { [ -z "$PROBE" ] || { kill "$PROBE" 2>/dev/null; wait "$PROBE" 2>/dev/null; }; PROBE=""; }
cleanup() { stop_probe; stop_load; [ -z "$AWAKE" ] || kill "$AWAKE" 2>/dev/null; }
trap cleanup EXIT
trap '[ -z "$OUT" ] || echo INTERRUPTED >> "$OUT/status.txt"; exit 130' INT TERM

# CPU use of processes that are not ours: "top" lists the busiest, "check"
# prints one line per broken limit. Only names on the list are written out;
# the repository is public and anything else is "other".
foreign() {
  ps -Ao pid=,pcpu=,comm= | sort -k2,2 -rn | awk -v mode="$1" -v own=" $$ $GEN $PROBE " \
    -v maxp=$MAX_PROC -v maxs=$MAX_SUM '
    BEGIN { n = split("rustc cargo clang ld yes gap_probe WindowServer mds mds_stores mdworker_shared" \
      " mediaanalysisd photoanalysisd triald backupd corespotlightd XprotectService launchd syspolicyd", a, " ")
      for (i = 1; i <= n; i++) known[a[i]] = 1 }
    { pid = $1; cpu = $2; $1 = $2 = ""; sub(/^ +/, ""); sub(/.*\//, "")
      if (index(own, " " pid " ")) next
      name = ($0 in known) ? $0 : "other"; sum += cpu
      if (mode == "top" && ++k <= 7) printf "%6.1f %s\n", cpu, name
      if (mode == "check" && cpu > maxp) printf "process %.1f%% %s\n", cpu, name }
    END { if (mode == "top") printf "%6.1f sum\n", sum
      if (mode == "check" && sum > maxs) printf "sum %.1f%%\n", sum }'
}
load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
cond() { echo "== $1 $(date '+%H:%M:%S') load: $(sysctl -n vm.loadavg)"; foreign top; }

# Wait for a quiet machine. Looks at load and processes only, never at data.
gate() {
  local t0=$SECONDS why
  while :; do
    why=$(foreign check | tr '\n' ';')
    awk -v l="$(load1)" -v m=$MAX_LOAD 'BEGIN { exit !(l < m) }' || why="load $(load1);$why"
    [ -z "$why" ] && { echo "gate passed after $((SECONDS - t0)) s"; return 0; }
    echo "gate $(date '+%H:%M:%S') not quiet: $why"
    [ $((SECONDS - t0)) -ge $GATE_WAIT ] && return 1
    sleep $GATE_POLL
  done
}
stop_attempt() { echo "$1" | tee -a "$OUT/status.txt"; exit 1; }

[ -z "$(git status --porcelain -- crates scripts/vector python/experiments $BASE/PROTOCOL.md $BASE/AMENDMENT_1.md Cargo.lock)" ] \
  || { echo "refused: commit the code, runner, evaluator and amendment first"; exit 2; }
pmset -g batt | grep -q 'AC Power' || { echo "refused: not on AC power"; exit 2; }
grep -qs '^VALID' $BASE/rerun_*/status.txt && { echo "refused: a valid attempt already exists"; exit 2; }
n=1; while [ -e "$BASE/rerun_$n" ]; do n=$((n + 1)); done
[ $n -le $MAX_ATTEMPTS ] || { echo "refused: $MAX_ATTEMPTS attempts used"; exit 2; }
cargo build --release --offline -p constellation-cli --example gap_probe || { echo "refused: build failed"; exit 2; }

OUT=$BASE/rerun_$n; mkdir "$OUT" || exit 2
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
{ echo "commit $(git rev-parse HEAD)"; sw_vers; rustc --version; echo "started $(date '+%Y-%m-%d %H:%M:%S')"
  pmset -g | grep -i lowpowermode; pmset -g therm; } > "$OUT/environment.txt" 2>&1
caffeinate -i -w $$ & AWAKE=$!

slot=0
for cm in Aw Ab Bw Bb Bb Bw Ab Aw; do
  slot=$((slot + 1)); if [ $slot -le 4 ]; then r=1; else r=2; fi
  c=${cm:0:1}; m=${cm:1:1}; [ "$m" = w ] && mode=wall || mode=busy
  tag="${cm}${r}"; log="$OUT/run_${tag}.log"
  echo "slot $slot condition $c heat_mode $mode round $r" > "$log"
  gate >> "$log" || stop_attempt "INVALID slot $slot ($tag): machine not quiet within $GATE_WAIT s"
  if [ "$c" = B ]; then for _ in 1 2 3 4 5 6 7 8 9 10; do yes > /dev/null & GEN="$GEN $!"; done; sleep 10; fi
  cond start >> "$log"
  REPS=20 DEVICES=metal HEAT_MODE=$mode "$BIN" > "$OUT/raw_${tag}.jsonl" 2>> "$log" & PROBE=$!
  dirty=""
  while kill -0 "$PROBE" 2>/dev/null; do
    dirty=$(foreign check | tr '\n' ';'); [ -z "$dirty" ] || break
    sleep $RUN_POLL
  done
  if [ -n "$dirty" ]; then
    cond contaminated >> "$log"
    stop_attempt "INVALID slot $slot ($tag): other work during the run: $dirty"
  fi
  wait "$PROBE"; rc=$?; PROBE=""
  echo "exit $rc" >> "$log"
  cond end >> "$log"
  stop_load
  [ $rc -eq 0 ] || stop_attempt "FAILED slot $slot ($tag): probe exit $rc"
  [ $slot -eq 8 ] || sleep $SETTLE
done
echo "VALID" | tee -a "$OUT/status.txt"
