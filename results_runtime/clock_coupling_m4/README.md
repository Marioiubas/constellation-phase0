# Clock coupling (M4): results

| Question | Verdict |
|---|---|
| **Q1** Is one clock state enough for the CPU? | **Not enough.** Labelled `cold`, it took 0.17 of its cold time after the GPU had been busy |
| **Q2** Is one enough for the GPU? | **Not measured.** After loading both devices, 81.9% of its labels were as intended; 95% was required |
| **Q3** What speeds up the "cold" CPU? | **GPU activity.** The host work that goes with it is not sufficient |
| **Q4** Coupled GPU, or an underfed one? | **Not measured,** because Q2 is not |

`PROTOCOL.md` was registered in `09ee1a0`, before any data, and ran unchanged. This is not a VC0 or VC1
gate run. It changes no runtime behaviour, level or gate.
- **Attempt 1:** 2026-12-29, 07:35–07:58, revision `09ee1a0`. Complete, so it is the result. No other
  attempt was made on this machine.
- **Start:** a script waited until the Mac had been quiet and untouched for 15 minutes. It never looked at
  data.
- **Correctness:** all 1,680 outputs were right.
- **Outside work:** two readings, one process at 83% and one at 114% CPU. Blocks 15 and 19 of the second
  process are dropped, as registered. That leaves 58 of 60. Keeping them would not move any ratio by more
  than 0.003.
- **Check:** a second program, written without the evaluator's code, gave the same ratios, and intervals
  within 0.02.

## Registered numbers
Ratios of median device time, with 99% intervals. Inside 0.80–1.25 counts as no change.

| Device, label | Comparison | `add` 2²⁰ | `matmul` 256³ |
|---|---|---|---|
| CPU, `cold` | `other` / `idle` | **0.173** (0.166–0.181) | **0.174** (0.169–0.187) |
| CPU, `warm` | `both` / `own` | 1.020 (1.000–1.040) | 1.003 (0.994–1.011) |
| GPU, `cold` | `other` / `idle` | 0.724 (0.629–0.930) | 1.015 (0.998–1.019) |
| GPU, `warm` | `both` / `own` | 1.210 (1.085–1.280) | 4.135 (3.776–4.151) |

**The GPU rows are printed because the evaluator prints them. They are not a result:** Q2 failed its own
check.

**Q3:** share of the CPU's speed-up that each preparation reproduces. At least 0.5 is sufficient.

| Preparation | `add` | `matmul` | Reading |
|---|---|---|---|
| `host_wake`: the same wake-ups, no GPU work | 0.03 (0.01–0.06) | 0.02 (0.01–0.04) | Not sufficient |
| `gpu_few`: GPU work, few wake-ups | 0.98 (0.95–1.02) | 0.99 (0.95–1.03) | Sufficient |

**Checks**

| Check | Value | Limit | |
|---|---|---|---|
| Known warm-up, `own` / `idle` | CPU 0.17 and 0.15; GPU 0.22 and 0.24 | < 0.80 | ✓ |
| Same against same, `idle2` / `idle` | 0.999 to 1.013, every interval contains 1 | contains 1 | ✓ |
| CPU labels | 100% in all four | ≥ 95% | ✓ |
| GPU labels | 100% in `idle`, `own`, `other`; **81.9% in `both`** | ≥ 95% | **✗** |
| `gpu_few`: GPU busy; process CPU time | 1.24; 0.13 of `other`'s | ≥ 0.90; ≤ 0.50 | ✓ |
| `host_wake`: process CPU time; wake-ups | 1.20; 0.98 of `other`'s | within 25% | ✓ |
| `both_full`: GPU busy | 99.8% of the load time | ≥ 95% | ✓ |

## What this means
- **The oracle's CPU observation is confirmed** on new data, by a registered test.
- **On this chip the CPU's speed under `cold` depends on what the GPU just did.** The registered
  consequence is a candidate, not a decision: condition on the pair of states.
- **A warm CPU did not need it.** With the CPU loaded, the GPU's state changed nothing for either op.
- **The mechanism is not shown.** Clocks and power were not read.

## Descriptive observations
Found by looking at the data afterwards, over the 58 clean blocks. None was registered, so each needs its
own test. All follow from `raw_*.jsonl`.

### 1. The GPU label came out backwards when both devices were loaded
`both` on the GPU, both ops together:

| Label | Trials | GPU time per load product | Products in 500 ms | GPU busy |
|---|---|---|---|---|
| `warm` | 95 | median 3.58 ms (1.45–3.74) | 94–264 | 336–392 ms |
| `cold` | 21 | median 0.88 ms (0.87–0.93) | 265–282 | 232–258 ms |

- **The trials labelled `cold` had the fast GPU, all 21 of them.** The tracker adds up busy *time*, and
  `warm` needs about 300 ms of it. A slow GPU takes longer over each product, so it collects more busy time
  from less work.
- **The timed `matmul` agrees:** 0.477 ms after a `warm` label, 0.157 ms after a `cold` one. After idling
  it takes 0.471 ms.
- **For `add` it is less clear** *(added after the first version of this page)*. When the load products had
  been slow (over 3 ms each), the next `matmul` ran at idle speed in 42 of 43 trials. The next `add` took
  0.145 ms (median of 35), against 0.117 ms after `both_full` and about 0.5 ms after idling.
- So here `warm` often meant a GPU at its cold speed *for `matmul`*. One label may not fit both ops, even on
  one device. This may also be part of C1-R1 *(hypothesis)*.
- **Loading the GPU alone was not always enough either:** after `own`, 17 of 58 `matmul` launches took about
  0.25 ms, twice the warm time, all labelled `warm`.

### 2. The slow GPU looks underfed, not slowed by the CPU
- With both devices loaded but the GPU never waiting (`both_full`), it was as fast as when loaded alone:
  `both_full` / `own` is 1.03 (0.94–1.04) for `add` and 1.00 (0.91–1.00) for `matmul`. All 116 labels were
  `warm`.
- In `both` the GPU was busy for 69% of the load time, in `own` for 82%.
- That fits what the trials before registration hinted at. **Q4 stays "not measured".**

### 3. GPU activity does not always speed up the CPU
- After `other`, 19 of 116 CPU trials took more than half of the cold median. After `gpu_few` it was 26 of
  116. After `own` and `both` it was none.
- So a pair of states would still miss about one case in six.

### 4. One busy core also speeds up the CPU
`one_core` / `idle` was 0.25 (0.19–0.28) for `add` and 0.18 (0.18–0.19) for `matmul`. Continuous work on
one core is enough; short wake-ups were not.

## Limits
- One machine, one session of 23 minutes, two ops, one kind and one length of load.
- `gpu_few` gave the GPU 24% more busy time than `other`. It shows what GPU activity can do.
- Work of the GPU driver outside the test process is not counted as host work. "GPU activity" includes it.
- GPU use by other programs was not measured.
- Metal and CPU share memory and power. Nothing carries over to a discrete GPU.
