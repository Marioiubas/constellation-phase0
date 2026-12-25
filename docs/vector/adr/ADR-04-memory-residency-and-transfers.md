# ADR-04: Memory residency and transfers (draft)

Status: **draft for independent review. Design only; nothing here is implemented or authorized.**
- The v0.1 freeze stands. This belongs to v0.3 (held), which also needs v0.2 and the X4 transfer
  curves.
- Statements marked *(hypothesis)* have no measurement behind them.

## Question
How does the runtime know which copies of a tensor are valid, where they are and when they can be
freed, and how does it stay inside each memory's limit, without suggesting that separate memories
are one pool?

## What v0.1 does
- **Within a run,** each tensor is written once, by its producer. A copy on a device takes one slot
  from the step that defines it to its last use there, and slots are reused (`memory.rs`).
- **Fences:** a slot is not rewritten until every reader of its old content has finished.
- **Faults:** a quarantined device's buffers are never touched or freed under running work.
  Confirmed copies elsewhere are recovered.
- **Between runs, nothing is kept.** Every run uploads its inputs and downloads its outputs.
- **Capacity:** `DeviceCaps::memory_bytes` is reported but not planned against. Running out is
  handled when an allocation fails, by leaving that device out for the rest of the run.

## Evidence
1. **Reuse within a run works.** A 24-op chain on Metal peaks at 512 KiB instead of 6.25 MiB (A6),
   and a property test over 200 random graphs finds no two live tensors in one slot.
2. **No tensor can go stale within a run,** because each is written once. Staleness only becomes
   possible when a tensor outlives a run. That is where the new risk is.
3. **What repeated uploads cost is not known.** Every run already records its transfers, but no
   study has reported their share of the total time.
4. **Metal buffers are in shared memory, yet inputs are still copied** into them
   (`MTLResourceOptions::StorageModeShared` with a host copy in `write`). Avoiding that copy on
   Apple hardware is possible in principle *(hypothesis: useful only for large inputs)*.
5. **Vulkan's buffer placement on discrete GPUs is a known problem.** Buffers prefer the small
   host-visible part of GPU memory, and later ones can land in system memory, so cost depends on
   allocation order (STATUS §4). A budget per device cannot describe that.
6. **No discrete GPU has run this code.** Everything measured is on one unified-memory machine.

## Proposed decision
1. **Measure first.** Before any residency code, report what share of end-to-end time goes to
   uploading inputs that did not change, on a real workload. If it is below a limit fixed in
   advance, stop here and record that.
2. **Start with read-only tensors that outlive a run,** such as model weights. The caller registers
   one, gets a handle and uses it in many runs. No tensor that outlives a run can be written. That
   removes staleness, versions and write-back from the first version.
3. **One record per copy:**

   | Field | Meaning |
   |---|---|
   | tensor id | identity of the content: handle, shape, dtype |
   | memory domain | the physical memory it occupies, not the device or API that reaches it |
   | state | `pending(ticket)`, `valid`, `lost` |
   | device generation | the generation it was made under; a quarantine or reset makes it `lost` |
   | bytes, last use | for budgets and eviction |

   - A copy becomes `valid` only when its transfer has completed and been checked. That is today's
     rule for copies within a run.
   - `lost` copies are never read. The tensor is uploaded again from the host copy, which the
     caller must keep.
4. **Budgets belong to memory domains.**
   - On Apple silicon the CPU and Metal share one domain and so one budget. Counting it twice would
     promise memory that does not exist.
   - One GPU seen through two APIs is also one domain.
   - Budget = reported capacity − reserve − what the run plan needs. A plan that does not fit is
     placed elsewhere or refused before it starts.
   - Reported capacity is not free capacity. A failed allocation is still handled as in v0.1.
5. **Eviction:** only `valid` copies that no planned or running work uses, least recently used
   first. Nothing is evicted during a run.
6. **Transfers stay explicit, planned and priced.** Moving a tensor between domains is always a
   copy that takes time and appears in the plan and the report.
7. **When in doubt, lose capacity, not safety.** If a device does not confirm that work has ended,
   its memory stays reserved, as in v0.1.

**Wording rule:** documents and APIs say "copies in separate memories". They never say pooled,
combined or shared VRAM.

## Left for later, each needing its own evidence
- Writable tensors that outlive a run, such as KV caches. These need versions: a write makes a new
  version and marks other copies stale.
- Peer copies between GPUs. No machine here has two.
- Zero-copy input on unified memory (evidence 4).
- Moving tensors to disk.

## Alternatives rejected
| Alternative | Why not |
|---|---|
| One address space over all devices | Hides transfers, which are what the planner has to price. It also suggests pooled memory |
| Versioned, writable tensors from the start | Brings in staleness (evidence 2) before there is a measured need (evidence 3) |
| Budget per device | Double-counts on unified memory, and cannot describe Vulkan heaps (evidence 5) |
| Automatic caching of inputs by content | Hashing every input costs time on every run, and memory stays occupied without the caller knowing |
| Rely on allocation failures instead of budgets | A failure mid-run costs a replan. The v0.3 plan requires refusing up front |

## How it would be accepted
In addition to the roadmap's v0.3 criteria, with thresholds fixed before the run:
1. Every graph gives the same outputs with residency on and off, within the existing tolerances.
2. Measured peak memory stays within the planned budget.
3. End-to-end time improves on the workload that justified the work. Fewer bytes moved is not
   enough.

**Negative controls:**
- using a handle after its device was quarantined must re-upload, never read the old copy;
- releasing a handle while a run uses it must wait or be refused;
- a working set larger than the budget must be refused or placed elsewhere;
- a test build that skips the generation check must fail the first control.

**Order of handling events:** the states above (`pending`, `valid`, `lost`, evicted, released) are
small enough for a deterministic simulation to explore orderings of upload, use, fault, eviction and
release. That checks the design, not the drivers.

**Rollback:** residency off, which is v0.1's behaviour.

## What has to be settled first
| Open point | Settled by |
|---|---|
| Is re-uploading a real cost? | Point 1 above. A measurement tool, allowed under the freeze; not written yet |
| What do transfers cost on a discrete GPU? | X4 on the Windows PC |
| Where do Vulkan buffers really land? | A real discrete Vulkan GPU |
| Which workload needs it? | A profile of a real NeuralSurgeon run (`interfaces/NEURALSURGEON.md`) |

## Questions for the reviewer
1. Is "read-only first" acceptable, given that it leaves out KV caches?
2. Who sets the reserve: a fixed fraction, or the caller?
