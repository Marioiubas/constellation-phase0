# Fault schedules against the real executor

This folder runs small schedules of faults against the unmodified `constellation-core` of a pinned commit, and writes
down every call to every device, every use of a task's files, and what is left at the end. It asks one question: does the
executor do what `docs/ARCHITECTURE.md` says when a device fails at a certain moment?

It is a tool for tests. It is no member of the workspace, nothing in `crates/` knows about it, and it changes no file
outside this folder except its own workflow.

## What a result means, and what it does not

- A result is an **implementation test on one host**: this code, built here, did this. It is no hardware validation, no
  observation of a system in use, and no proof. No real GPU takes part.
- No result counts for the gates G1 or G2 of Phase 0, and nothing here says anything about speed.
- `known.json` holds what a model of the two commits predicts for each scenario. The model was written from the source
  and is a simulation. That a run agrees with it says that the two agree, and not that either is right.
- Costs, admission, calibration, the choice of a device, and several threads on one runtime are not tested. The harness
  sets the prices so that each operation lands on the device that the scenario names.

## Running it

```sh
harness/fault-schedule/build.sh f38e3d1 /tmp/fs
H=/tmp/fs/target/release
$H/fault-schedule check --out /tmp/fs-check harness/fault-schedule/scenarios/*.json
$H/fault-schedule run --out /tmp/fs-runs --runs 3 --program $H/constellation \
    --known harness/fault-schedule/known.json harness/fault-schedule/scenarios/*.json
```

It needs Linux on x86-64, Rust as in `ci.yml`, `git`, `tar` and `sha256sum`. `build.sh` knows two commits: `0a79ab6`,
before the repairs of 2026-12-31, and `f38e3d1`, with them. The exit status of `run` is 1 if a run differs from
`known.json` or says nothing; a check that fails *as known* is no error. `run --out DIR` leaves in `DIR`:

| Place | Content |
| --- | --- |
| `runs/NAME/N/calls.log` | every call to every device with its answer, the uses of files, the ends: one line each |
| `runs/NAME/N/found.txt` | why the run says nothing, or which checks fail and where |
| `runs/NAME/N/out` | the files that a scenario's tasks left |
| `observations/NAME.json` | all runs of a scenario in the format `chronos-observation/1` |

`fault-schedule judge SCENARIO LOG` reads one `calls.log` again.

## How a fault gets to its place

A scenario (`chronos-scenario/1`) names each fault by what it strikes: "the second `wait` on `d0`, counted from tick 100".
A device is wrapped twice. The outer wrapper, the recorder, writes down what the executor asked and what it was told. The
inner one, the placer, counts and answers the named call with an error, and holds back a calculation that hangs. Each error
carries the number of its fault, so it can be followed into every report.

There are three engines:

- `late`: a scripted device that begins a calculation only when a wait needs it.
- `cpu`: Constellation's own `CpuDevice`, which works at once on a thread of its own.
- `program`: the unmodified program `constellation cmesh-task` with its own CPU devices. No fault of a device can be
  placed there and no call is seen, so it runs only the scenarios whose faults are outside the devices, and the checks
  `k2` to `k7` and `k9` say `not_observable`.

With `late` and `cpu`, a task is a process of this harness that calls the same `run_task` as the program, on wrapped
devices. In all three engines a full disk is the kernel's `/dev/full`, put in the place of the temporary file when the task
is about to open it, and a kill is a SIGKILL that comes while the task is stopped at the first system call of the named
step (`src/trace.rs`, a small `ptrace` tracer).

## How it knows that the fault was there

`src/witness.rs` counts again from `calls.log` alone and shares no code with the placer. It expects an answer for every
single call and refuses the run if one is different, if an operation is on another device than the scenario says, or if a
step is taken that a kill should have prevented. Such a run is inconclusive: it says nothing, and `run` ends with 1.

`fault-schedule check` tests that. It puts each fault of each scenario somewhere else (another count, device, call, kind,
step, or nowhere) and lets the witness compare with the unchanged scenario; it changes single lines of right logs; and it
breaks each of the ten checks in logs in which it holds. It ends with 1 if a displaced fault is neither noticed nor
without any effect, if a changed line is not noticed, or if a check never fails.

What the witness cannot see: the recorder itself, which it has to believe; the exit status and the end of a process, which
it takes from the kernel; and a fault whose place the run never reaches. The last one is no mistake; `faults_that_struck`
counts the faults that were met.

## The checks

They are read from the log by `src/judge.rs`. "Device fault" means a device error or a timeout; since `f38e3d1` also a wait
that is refused for lack of memory. Where the two commits document different rules, each is held to its own.

| Check | What has to hold |
| --- | --- |
| `k1-same-result` | A run that succeeds returns what an undisturbed run returns, and never uses a late result |
| `k2-no-memory-in-use` | No memory is read, written or freed while an outstanding calculation may use it |
| `k3-another-device-does-it` | A run with a healthy device left and not more failures than recoveries succeeds |
| `k4-left-alone-after-a-fault` | After a device fault the run gives the device nothing more. At `0a79ab6` that includes freeing; at `f38e3d1` freeing counts while work of the device is outstanding |
| `k5-quarantine-is-for-faults` | In quarantine are exactly the devices that had a device fault |
| `k6-memory-comes-back` | After a run, memory that nothing uses any more is freed |
| `k7-only-allowed-devices` | Only allowed devices are used, none in quarantine, and none again that was out of memory |
| `k8-ok-file-is-this-run` | A `result.json` that says ok is of this task and holds what its run returned, and no old `report.txt` stays |
| `k9-every-fault-is-told` | The report of a run and the answer of a restore name every fault |
| `k10-exit-status-0-means-success` | Exit status 0 means that the run succeeded; at `f38e3d1` also that every output is finite |

`old-work-still-out` fails `k4` at both commits. A restored device whose old calculation is still out fails again in the
next run, and the memory of that run is freed in it. `docs/ARCHITECTURE.md` says that nothing of such a device is freed while work of
it is outstanding. The memory was not in use, so this is a question to the document or the code, and no danger was seen.

## Source

Written by an AI agent for the owner of this repository. It uses the standard library and `serde_json`, in the version that
the root `Cargo.lock` has. The scenarios are copies and keep the digests that the model's predictions name.
