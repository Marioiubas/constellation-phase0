# Tracker variants (M4): protocol amendment 1, for the rerun

Status: **in force from the commit that adds it (2026-12-22).** That commit also holds the runner
and the evaluator, and was made before any rerun data existed. The runner refuses to start if any
of them has uncommitted changes.

`PROTOCOL.md` stays as registered. This file changes only what is listed here.

## Why
The first run (2026-12-20) is inconclusive. An unrelated build ran during 6 of its 8 slots, so
condition A was not unloaded (`README.md`). Its data had been seen when this amendment was
written. The questions, metrics, thresholds and decision rules are therefore left alone.

## Unchanged
- Q1 and Q2, all definitions, the settle values and every decision rule.
- Probe source and settings: Metal, 20 reps, matmul 512³ and add 2²⁰, 5 samples per warm pass.
- Conditions A and B (10 × `yes`, started 10 s before), heat modes, and the order
  Aw Ab Bw Bb Bb Bw Ab Aw.
- The first run's data, logs and report. They are not pooled with the rerun.

## Changes
1. **Quiet-machine gate before every slot,** before any load generator starts. All must hold:
   - 1-minute load average below 4;
   - no single process above 50% CPU;
   - all processes together at or below 150% CPU (of 1000% on this 10-core machine).

   The runner checks every 15 s. After 20 minutes without a pass it stops the attempt. Each failed
   check is logged.
2. **The same two CPU limits during every slot,** checked every 5 s. The probe and its load
   generators are excluded. The load average is not used here, because condition B raises it by
   design. If a limit is broken, the attempt stops at once. A start-only check would miss a build
   that begins mid-slot.
3. **Idle time between slots: 180 s instead of 60 s,** the same after every slot. The load average
   needs about that long to fall after a B slot. With 60 s, only the slots after B would wait
   longer at the gate, and so start cooler.
4. **All or nothing.** An attempt is valid only if all 8 slots finish within the limits. Slots are
   not repeated or replaced, because that would change the order.
5. **At most 3 attempts.** The first valid one is the result, and the runner refuses to start
   another after it. Stopping depends on load, processes and exit codes, never on measured values.
   Every attempt is kept in its own `rerun_<n>/` and reported, including invalid and interrupted
   ones. The evaluator refuses invalid ones. If no attempt is valid, the result is "not measured".
6. **Process names:** only names on a fixed list of system and build tools are logged. All others
   appear as `other`. This replaces redaction by hand.
7. **Runner behaviour:** it stops on interrupt, where the first version carried on. It needs AC
   power, builds the probe from the commit it records, and keeps the Mac awake while it runs. It
   also records the OS, compiler, low-power mode and thermal warnings. It changes no system
   setting.

## Added to the report (not decision rules)
The first run's control barely showed the problem, which made "no effect" uninformative. The
evaluator now also prints two flags. The verdict is reported as the rules give it, with the flags
beside it.
- **`shift_reproduced`:** both Bw runs have at least 5% non-warm labels. The 5% comes from the
  `gap_probe_m4` protocol. If false, Q1's s\* and a Q2 "no effect" are reported as uninformative.
- **`partial_reachable`:** both Bw fast fractions are at most 0.90. Above that, the "+0.10" that
  "partial" needs is impossible.

## Differences from the first run to keep in mind
- The probe is rebuilt from a later commit. Its own source, the Metal backend, the lock file and
  the tracker are unchanged since `8d154a2`. The runtime's executor did change, but the probe
  launches on the device directly and does not use it.
- The in-slot check runs `ps` every 5 s, in all conditions alike. The first run had no such check.
- Unloaded slots should now be quieter, so W and T may differ from the first run's 1.52 and
  2.33 ms.

## Limits that remain
- One machine and two runs per cell, as before.
- The CPU limits do not see GPU use by other programs. Close programs that draw or compute on the
  GPU before starting.
- `ps` reports a decaying average, so very short bursts can go unseen.
- B slots starve other processes of CPU, so background work is harder to detect there.

## Running it
Needs about 30 minutes on AC power with nobody using the Mac. Commit first, then:

```bash
bash scripts/vector/tracker_variants_run.sh
```

After a valid attempt `<n>`:

```bash
python3 python/experiments/tracker_variants_eval.py --data results_runtime/tracker_variants_m4/rerun_<n> --json results_runtime/tracker_variants_m4/rerun_<n>/report.json
```
