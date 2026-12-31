# Fault schedules against the real executor

This folder runs small schedules of faults against the unmodified `constellation-core` of a pinned commit, and writes
down every call to every device, every use of a task's files, and what is left at the end. It asks one question: does the
executor do what `docs/runtime/ARCHITECTURE.md` says when a device fails at a certain moment?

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

`src/witness.rs` counts again from `calls.log` alone, with code of its own. It expects an answer for every single call,
and it notices if one is different, if an operation is on another device than the scenario says, if a step of a task comes
without the steps before it, or if a step is taken that a kill should have prevented. Such a run is inconclusive, and `run`
ends with 1: what a check found wrong before that line still counts, and nothing after it does. An executor that uses a
device it must not use also leaves the schedule, so an inconclusive run is worth reading (`found.txt`).

The witness and the placer share the reader of scenarios (`src/scenario.rs`) and the table that says which use of a file
begins which step (`src/trace.rs`). They also need the same rule for which devices a run goes on without. It is written
down three times, in the placer, the witness and the judge, and the last two are compared at each plan.

`fault-schedule check` tests all of this in five ways, and ends with 1 if one of them fails:

- It reads each scenario a second time, with other code, and compares what was understood, also for two scenarios that use
  every key and every word of the format.
- It puts single faults into the scenarios that have none, and looks for them by the words of the file and of the log,
  without the reader of scenarios, the placer or the witness.
- It puts each fault of each scenario somewhere else (another count, device, call, kind, step, or nowhere). The witness,
  which has the unchanged scenario, has to notice, or the fault has to be without any effect.
- It changes or adds single lines of right logs, each of which the witness has to notice.
- It breaks each rule of the ten checks in logs in which the check holds, and says at how many places that is seen. Each
  has to be seen somewhere. Not every place breaks the rule: memory that is kept may still be in use, for example.

What this cannot see:

- The recorder, which has to be believed, and what the kernel says about the end of a process.
- A fault whose place the run never reaches. That is no mistake; `faults_that_struck` counts the faults that were met.
- How the run of a task ended that is killed, or that cannot write its files: the task ends before anything could say it.
  `k5`, `k6` and `k9` of such a scenario then say `not_observable`, and so do `k1` and `k3` unless all outputs had been
  read. A failure that is seen still counts. `run` names the checks that it could not observe, and does not compare them
  with `known.json`. One such task hides the pass of another task in the same scenario, but no failure.
- How a task ended that broke down, with an exit status other than 0 and 1: the run is inconclusive, because it may be the
  harness's own fault. What the task left behind is still judged.
- Which devices a plan chose. `k7` sees only the devices that were called; the model's `k7` also sees the plan.
- An executor that asks for ever: it is stopped after 100,000 lines or 60 seconds, and the run is inconclusive.

## The checks

They are read from the log by `src/judge.rs`. "Device fault" means a device error or a timeout; since `f38e3d1` also a wait
that is refused for lack of memory. Where the two commits document different rules, each is held to its own.

| Check | What has to hold |
| --- | --- |
| `k1-same-result` | A run that succeeds returns what an undisturbed run returns, and never uses a late result |
| `k2-no-memory-in-use` | No memory is read, written or freed while an outstanding calculation may use it |
| `k3-another-device-does-it` | A run with a healthy device left and not more failures than recoveries succeeds |
| `k4-left-alone-after-a-fault` | After a device fault the run reserves and writes no memory on the device and submits nothing to it. At `0a79ab6` it frees nothing either; at `f38e3d1`, nothing while work of the device is outstanding. Reading and synchronizing are not checked |
| `k5-quarantine-is-for-faults` | In quarantine are exactly the devices that had a device fault |
| `k6-memory-comes-back` | After a run, memory that nothing uses any more is freed |
| `k7-only-allowed-devices` | Only allowed devices are used, none in quarantine, and none again that was out of memory |
| `k8-ok-file-is-this-run` | A `result.json` that says ok is of this task and holds what its run returned, and no old `report.txt` stays |
| `k9-every-fault-is-told` | The report of a run and the answer of a restore name every fault |
| `k10-exit-status-0-means-success` | Exit status 0 means that the run succeeded; at `f38e3d1` also that every output is finite |

`old-work-still-out` fails `k4` at both commits. A restored device whose old calculation is still out fails again in the
next run, and the memory of that run is freed in it. `docs/runtime/ARCHITECTURE.md` says that nothing of such a device is freed while work of
it is outstanding. The memory was not in use, so this is a question to the document or the code, and no danger was seen.

## Source

Written by an AI agent for the owner of this repository. It uses the standard library and `serde_json`, in the version that
the root `Cargo.lock` has. The scenarios are copies and keep the digests that the model's predictions name.
