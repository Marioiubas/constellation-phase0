#!/bin/bash
# Runner for results_runtime/clock_coupling_m4/PROTOCOL.md.
# Usage: bash scripts/vector/clock_coupling_run.sh [second]   (about 30 minutes)
# "second" is for the second M4 machine; its attempts go to second_machine/.
# Exit: 0 complete, 1 invalid or failed attempt, 2 refused to start,
# 130 interrupted. Every attempt keeps its own directory.
# The quiet-machine limits are those of tracker_variants_run.sh.
set -u
export LC_ALL=C
BASE=results_runtime/clock_coupling_m4
case "${1:-}" in
  "") RUNS=$BASE ;;
  second) RUNS=$BASE/second_machine ;;
  *) echo "refused: unknown argument"; exit 2 ;;
esac
BIN=${CARGO_TARGET_DIR:-target}/release/examples/clock_coupling
MAX_LOAD=4        # gate: 1-minute load average
MAX_PROC=50       # gate and in-run: % CPU of one process not ours
MAX_SUM=150       # gate and in-run: % CPU of all processes not ours
GATE_POLL=15
GATE_WAIT=1200    # longest wait for a quiet machine, s
RUN_POLL=5
MAX_ATTEMPTS=3
MAX_BAD=3         # blocks per process that may be lost to outside work
MAX_PAUSE=60      # a longer gap between two checks means the machine slept, s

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
grep -q '^Status: \*\*registered' $BASE/PROTOCOL.md || { echo "refused: the protocol is still a draft"; exit 2; }
on_ac() { pmset -g batt | grep -q 'AC Power'; }
on_ac || { echo "refused: not on AC power"; exit 2; }
[ "$(sysctl -n machdep.cpu.brand_string)" = "Apple M4" ] || { echo "refused: not an Apple M4"; exit 2; }
grep -qs '^COMPLETE' $RUNS/attempt_*/status.txt && { echo "refused: a complete attempt already exists"; exit 2; }
n=1; while [ -e "$RUNS/attempt_$n" ]; do n=$((n + 1)); done
[ $n -le $MAX_ATTEMPTS ] || { echo "refused: $MAX_ATTEMPTS attempts used"; exit 2; }
cargo build --release --offline -p constellation-cli --example clock_coupling || { echo "refused: build failed"; exit 2; }

OUT=$RUNS/attempt_$n; mkdir -p "$OUT" || exit 2
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
{ echo "commit $(git rev-parse HEAD)"; sw_vers; rustc --version; echo "started $(date '+%Y-%m-%d %H:%M:%S')"
  pmset -g | grep -i lowpowermode; pmset -g therm; } > "$OUT/environment.txt" 2>&1
caffeinate -i -w $$ & AWAKE=$!
log=$OUT/run.log
: > "$OUT/dirty.txt"
for p in 1 2; do
  raw=$OUT/raw_$p.jsonl
  gate >> "$log" || stop_attempt "INVALID machine not quiet within $GATE_WAIT s before process $p"
  cond "start $p" >> "$log"
  # Every setting is the registered default; the environment cannot change it.
  env -u BLOCKS -u IDLE_MS -u LOAD_MS -u TRIAL SEED=$p "$BIN" > "$raw" 2>> "$log" & PROBE=$!
  bad=" "; seen=$(date +%s)
  while kill -0 "$PROBE" 2>/dev/null; do
    on_ac || stop_attempt "INVALID power was unplugged during process $p"
    t=$(date +%s); [ $((t - seen)) -le $MAX_PAUSE ] || stop_attempt "INVALID the machine slept during process $p"
    seen=$t
    why=$(foreign check | tr '\n' ';')
    if [ -n "$why" ]; then
      now=$(date +%s)
      echo "$now $why" >> "$OUT/dirty.txt"
      last=$(grep '"phase":"block"' "$raw" | grep '"edge":"begin"' | tail -1)
      block=$(echo "$last" | sed -n 's/.*"block":\([0-9]*\).*/\1/p')
      [ -n "$block" ] || { cond contaminated >> "$log"; stop_attempt "INVALID other work before the first block of process $p: $why"; }
      # The evaluator also gives a block the 10 s after it: count both.
      began=$(echo "$last" | sed -n 's/.*"unix_s":\([0-9]*\).*/\1/p')
      hit=$block; [ "$block" -gt 0 ] && [ $((now - began)) -le 11 ] && hit="$((block - 1)) $block"
      for b in $hit; do case "$bad" in *" $b "*) ;; *) bad="$bad$b " ;; esac; done
      [ "$(echo "$bad" | wc -w)" -le $MAX_BAD ] \
        || { cond contaminated >> "$log"; stop_attempt "INVALID other work in more than $MAX_BAD blocks of process $p: $why"; }
    fi
    sleep $RUN_POLL
  done
  wait "$PROBE"; rc=$?; PROBE=""
  cond "end $p" >> "$log"
  [ $rc -eq 0 ] || stop_attempt "FAILED probe exit $rc in process $p"
done
echo "COMPLETE" | tee -a "$OUT/status.txt"
