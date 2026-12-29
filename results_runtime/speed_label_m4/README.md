# Speed label (M4): status

**No result yet.** Two of at most three attempts are used, and both are void because other work on the
Mac broke the quiet-machine limit (no process above 50% CPU, at most 3 lost blocks per process).
The question, the rules and the limits are in [PROTOCOL.md](PROTOCOL.md) and have not changed.

| Attempt | Ran (2026-12-29) | Why it is void |
|---|---|---|
| [1](attempt_1/) | 11:01 to 11:11 | Two bursts of other work (121% and 67.6% CPU), four blocks lost. The process was not identified. |
| [2](attempt_2/) | 19:06 to 19:08 | Spotlight indexing (`mds_stores`), 67 to 92% CPU in three checks in a row. |

The partial data of both attempts is kept and has not been evaluated. Only the setup timings of
attempt 1 were seen. No conclusion may be drawn from either.

The first complete attempt is the result. If the third is void too, this protocol ends without one.
