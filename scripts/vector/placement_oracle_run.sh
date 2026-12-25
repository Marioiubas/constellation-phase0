#!/bin/bash
# Runner for results_runtime/placement_oracle_m4/PROTOCOL.md.
# Usage: bash scripts/vector/placement_oracle_run.sh   (about 90 minutes)
# Exit: 0 complete, 1 invalid or failed attempt, 2 refused to start,
# 130 interrupted. Every attempt keeps its own directory.
# The quiet-machine limits are those of tracker_variants_run.sh.
set -u
export LC_ALL=C
BASE=results_runtime/placement_oracle_m4
BIN=${CARGO_TARGET_DIR:-target}/release/examples/placement_oracle
MAX_LOAD=4        # gate: 1-minute load average
MAX_PROC=50       # gate and in-run: % CPU of one process not ours
MAX_SUM=150       # gate and in-run: % CPU of all processes not ours
GATE_POLL=15
GATE_WAIT=1200    # longest wait for a quiet machine, s
RUN_POLL=5
MAX_ATTEMPTS=3
MAX_BAD_REPS=2    # stage-2 reps that may be lost to outside work

PROBE=""; AWAKE=""; OUT=""
cleanup() {
  [ -z "$PROBE" ] || { kill "$PROBE" 2>/dev/null; wait "$PROBE" 2>/dev/null; }
  [ -z "$AWAKE" ] || kill "$AWAKE" 2>/dev/null
}
trap cleanup EXIT
trap '[ -z "$OUT" ] || echo INTERRUPTED >> "$OUT/status.txt"; exit 130' INT TERM

# CPU use of processes that are not ours: "top" lists the busiest, "check"
# prints one line per broken limit. Only names on the list are written out;
# the repository is public and anything else is "other".
foreign() {
  ps -Ao pid=,pcpu=,comm= | sort -k2,2 -rn | awk -v mode="$1" -v own=" $$ $PROBE " \
    -v maxp=$MAX_PROC -v maxs=$MAX_SUM '
    BEGIN { n = split("rustc cargo clang ld yes WindowServer mds mds_stores mdworker_shared" \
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

[ -z "$(git status --porcelain -- crates scripts/vector python/experiments $BASE/PROTOCOL.md Cargo.lock)" ] \
  || { echo "refused: commit the probe, runner, evaluator and protocol first"; exit 2; }
git ls-files --error-unmatch $BASE/PROTOCOL.md >/dev/null 2>&1 || { echo "refused: protocol not committed"; exit 2; }
pmset -g batt | grep -q 'AC Power' || { echo "refused: not on AC power"; exit 2; }
grep -qs '^COMPLETE' $BASE/attempt_*/status.txt && { echo "refused: a complete attempt already exists"; exit 2; }
n=1; while [ -e "$BASE/attempt_$n" ]; do n=$((n + 1)); done
[ $n -le $MAX_ATTEMPTS ] || { echo "refused: $MAX_ATTEMPTS attempts used"; exit 2; }
cargo build --release --offline -p constellation-cli --example placement_oracle || { echo "refused: build failed"; exit 2; }

OUT=$BASE/attempt_$n; mkdir "$OUT" || exit 2
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
{ echo "commit $(git rev-parse HEAD)"; sw_vers; rustc --version; echo "started $(date '+%Y-%m-%d %H:%M:%S')"
  pmset -g | grep -i lowpowermode; pmset -g therm; } > "$OUT/environment.txt" 2>&1
caffeinate -i -w $$ & AWAKE=$!
log=$OUT/run.log
gate >> "$log" || stop_attempt "INVALID machine not quiet within $GATE_WAIT s"
cond start >> "$log"
# Every setting is the registered default; the environment cannot change it.
env -u R1 -u R2 -u COLD_MS -u HEAT_MS -u COLD_REPEATS -u GRAPHS -u SEED \
  "$BIN" > "$OUT/raw.jsonl" 2>> "$log" & PROBE=$!
: > "$OUT/dirty.txt"; bad=" "
while kill -0 "$PROBE" 2>/dev/null; do
  why=$(foreign check | tr '\n' ';')
  if [ -n "$why" ]; then
    echo "$(date +%s) $why" >> "$OUT/dirty.txt"
    rep=$(grep '"phase":"stage2"' "$OUT/raw.jsonl" | tail -1 | sed -n 's/.*"rep":\([0-9]*\).*/\1/p')
    # Before stage 2 there is nothing to drop: calibration and selection
    # would carry the outside work into every result.
    [ -n "$rep" ] || { cond contaminated >> "$log"; stop_attempt "INVALID other work before stage 2: $why"; }
    # The evaluator also gives a rep the 10 s after it: count both.
    began=$(grep '"phase":"stage2"' "$OUT/raw.jsonl" | grep '"edge":"begin"' | tail -1 | sed -n 's/.*"unix_s":\([0-9]*\).*/\1/p')
    hit=$rep; [ "$rep" -gt 0 ] && [ $(($(date +%s) - began)) -le 11 ] && hit="$((rep - 1)) $rep"
    for r in $hit; do case "$bad" in *" $r "*) ;; *) bad="$bad$r " ;; esac; done
    [ "$(echo "$bad" | wc -w)" -le $MAX_BAD_REPS ] \
      || { cond contaminated >> "$log"; stop_attempt "INVALID other work in more than $MAX_BAD_REPS stage-2 reps: $why"; }
  fi
  sleep $RUN_POLL
done
wait "$PROBE"; rc=$?; PROBE=""
cond end >> "$log"
[ $rc -eq 0 ] || stop_attempt "FAILED probe exit $rc"
echo "COMPLETE" | tee -a "$OUT/status.txt"
