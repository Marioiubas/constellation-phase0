#!/bin/bash
# Runner for results_runtime/idle_pair_m4/PROTOCOL.md: two exports, at least
# 4 h apart, each after 10 idle minutes.
# Usage: bash scripts/vector/idle_pair_run.sh   (hours; mostly waiting)
# The TEST_ variables are for trying the script out. They are recorded, and the
# evaluator refuses data taken with them.
# Exit: 0 both exports taken, 1 failed, 2 refused, 3 never idle.
set -u
export LC_ALL=C
OUT=results_runtime/idle_pair_m4/run_1
BIN=${CARGO_TARGET_DIR:-target}/release/constellation
MAX_LOAD=2.5; MAX_PROC=20            # protocol 3.3, 10 cores
POLL=${TEST_POLL:-15}; NEED=${TEST_NEED:-40}; GAP=${TEST_GAP:-14400}; AFTER=${TEST_AFTER:-20}
GIVE_UP=${TEST_GIVE_UP:-345600}
PROBE=""
trap '[ -z "$PROBE" ] || kill "$PROBE" 2>/dev/null' EXIT
trap '[ ! -d "$OUT" ] || echo INTERRUPTED >> "$OUT/status.txt"; exit 130' INT TERM

# One JSON reading. The repository is public: only listed names are written.
reading() { # export phase
  local load; load=$(sysctl -n vm.loadavg | awk '{print $2}')
  ps -Ao pid=,pcpu=,comm= | awk -v own=" $$ $PROBE " -v e="$1" -v ph="$2" -v l="$load" -v t="$(date +%s)" '
    BEGIN { n = split("rustc cargo clang ld yes WindowServer mds mds_stores mdworker_shared" \
      " mediaanalysisd photoanalysisd triald backupd corespotlightd XprotectService launchd syspolicyd", a, " ")
      for (i = 1; i <= n; i++) known[a[i]] = 1; name = "none"; max = 0 }
    { pid = $1; c = $2; $1 = $2 = ""; sub(/^ +/, ""); sub(/.*\//, "")
      if (index(own, " " pid " ")) next
      sum += c; if (c > max) { max = c; name = ($0 in known) ? $0 : "other" } }
    END { printf "{\"export\":%d,\"phase\":\"%s\",\"unix_s\":%d,\"load1\":%.2f,\"max_proc\":%.1f,\"max_name\":\"%s\",\"sum\":%.1f}\n", e, ph, t, l, max, name, sum }'
}
idle() { echo "$1" | sed 's/[{}"]//g; s/[:,]/ /g' | awk -v m=$MAX_LOAD -v p=$MAX_PROC \
  '{ for (i = 1; i < NF; i++) v[$i] = $(i + 1); exit !(v["load1"] <= m && v["max_proc"] <= p) }'; }
wait_idle() { local ok=0
  while [ $ok -lt $NEED ]; do
    [ "$(date +%s)" -lt $DEADLINE ] || return 1
    sleep "$POLL"
    if idle "$(reading 0 gate)" && pmset -g batt | grep -q 'AC Power'; then ok=$((ok + 1)); else ok=0; fi
  done; }

[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "refused: uncommitted changes"; exit 2; }
git ls-files --error-unmatch results_runtime/idle_pair_m4/PROTOCOL.md > /dev/null 2>&1 || { echo "refused: protocol not committed"; exit 2; }
[ ! -e "$OUT" ] || { echo "refused: this pair was already started"; exit 2; }
cargo build --release --locked --offline -p constellation-cli || { echo "refused: build failed"; exit 2; }
mkdir -p "$OUT"
commit=$(git rev-parse HEAD)
shasum -a 256 "$BIN" | cut -d' ' -f1 > "$OUT/binary.sha256"
{ echo "commit $commit"; sw_vers; rustc --version
  sysctl machdep.cpu.brand_string hw.perflevel0.logicalcpu hw.perflevel1.logicalcpu hw.memsize
  pmset -g | grep -i lowpowermode
  echo "settings poll=$POLL need=$NEED gap=$GAP after=$AFTER load=$MAX_LOAD proc=$MAX_PROC"; } > "$OUT/environment.txt" 2>&1
caffeinate -i -w $$ &
DEADLINE=$(($(date +%s) + GIVE_UP))
for e in 1 2; do
  wait_idle || { echo "NOT_MEASURED no idle window for export $e" | tee -a "$OUT/status.txt"; exit 3; }
  { echo "== export $e start"; pmset -g therm; memory_pressure -Q; } >> "$OUT/run.log" 2>&1
  reading $e start >> "$OUT/conditions.jsonl"
  "$BIN" mesh-capabilities --cold-repeats 10 --warm-repeats 10 --source-commit "$commit" \
    --out "$OUT/export_$e.json" --raw-out "$OUT/raw_$e.jsonl" >> "$OUT/run.log" 2>&1 & PROBE=$!
  while sleep "$POLL"; kill -0 $PROBE 2>/dev/null; do reading $e during >> "$OUT/conditions.jsonl"; done
  wait $PROBE; rc=$?; PROBE=""
  reading $e end >> "$OUT/conditions.jsonl"
  { echo "== export $e end, exit $rc"; pmset -g therm; memory_pressure -Q; } >> "$OUT/run.log" 2>&1
  [ $rc -eq 0 ] || { echo "FAILED export $e exit $rc" | tee -a "$OUT/status.txt"; exit 1; }
  for ((i = 0; i < AFTER; i++)); do sleep "$POLL"; reading $e after >> "$OUT/conditions.jsonl"; done
  [ $e = 2 ] || sleep "$GAP"
done
echo COMPLETE | tee -a "$OUT/status.txt"
