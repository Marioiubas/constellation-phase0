# Idle export pair (M4): results

**Both exports broke the idle rule, so this pair is not gate evidence for VC0.** Within the pair,
conditions 1 and 3 are met and condition 2 is not. Whether VC0 is passed is for the independent
reviewer.

`PROTOCOL.md` was registered in `678660a`, before any data, and ran unchanged. It allows one pair and
no retries.
- **Exports:** 16:34–16:39 and 22:09–22:14 on 2026-12-28, 5.5 hours apart, each after 10 idle minutes.
- **Revision:** `bc726bf`.
- **Data:** `run_1/` holds both exports, all 1,600 samples of each, the condition readings and
  `report.json`.

## Idle rule: not met
| | Export 1 | Export 2 | Limit |
|---|---|---|---|
| Load at start | 1.37 | 2.34 | 2.5 |
| Load at end | **3.71** | **3.77** | 2.5 |
| Busiest other process | **28.8%** (1 of 21 readings) | 17.6% | 20% |
| Load 5 minutes later | 1.61 | 2.65 | none |

**The export's own work very likely broke the end-load limit,** as the protocol expected. In both
exports the load stayed at or below 2.4 until the warm CPU pass, which uses every core for the last
20 seconds. It then rose to 3.62 and 4.45, with all other processes together at 3% and 12% CPU.

## VC0 conditions
**1. Run record: met.** No field is missing.

**2. Agreement: not met.** One of four statistics is inside export 1's interval:

| Device, pass | Export 1 (µs) | 95% interval | Export 2 (µs) | Change | Inside |
|---|---|---|---|---|---|
| CPU cold | 773.2 | 761.5–778.6 | 726.4 | −6.0% | no |
| CPU warm | 110.6 | 109.5–112.8 | 112.6 | +1.8% | **yes** |
| Metal cold | 221.0 | 218.4–222.3 | 215.9 | −2.3% | no |
| Metal warm | 50.5 | 50.4–50.8 | 63.0 | **+24.7%** | no |

**3. Labels: met.** All samples have the label of their pass, 1,600 of 1,600 in both exports.

## Descriptive observations (not part of the conditions)
- **The change in warm Metal comes from a few groups, not from all of them.** The median ratio over the
  40 groups is 1.00. Twelve groups were 1.4 to 4.0 times slower in export 2: `fill`, `copy`, `mul` and
  `softmax_rows`, at three sizes each. One group was faster (0.68).
- **These groups were slow as a whole,** in nearly every repetition, and still faster than cold. That
  looks like an intermediate clock state *(hypothesis: clocks were not read)*.
- **Every one of those samples was labelled `warm`.** Condition 3 compares the label with the pass, not
  with the speed, so it cannot see this. The tracker rerun found the same gap
  (`../tracker_variants_m4/`).
- **Other processes were busier during export 2:** typically 42% CPU in total against 17%, with
  WindowServer at 16% against 7%. Whether that caused the slow groups is unknown. GPU use by other
  programs was not measured.

## Limits
- One machine, one pair, Constellation's own kernels only.
- Condition 2 is strict. Four independent statistics would all agree only about 48% of the time on an
  unchanged machine. A 25% change is far outside that kind of noise; the 2–6% changes may not be.
- The repetitions of a group run back to back, so the intervals are probably too narrow.
