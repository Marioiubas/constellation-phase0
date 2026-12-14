# M2 — Studio-Willingness Package (v3; approved — recruitment authorized pending recipient selection)

Purpose: the market evidence pack's M2 line ([07-go-no-go.md](07-go-no-go.md)).
Kill trigger: **no external studio commitment by G3 kills the commercial product
track**. Nothing below is sent until the program owner approves it and selects
recipients.

## Cohort design (pre-registered)

Stratified — protected titles are IN scope here (their anti-cheat feasibility is
M5's question, not a recruitment filter):

| Cohort | Completed interviews |
|---|---|
| Protected multiplayer titles (kernel anti-cheat) | 3 |
| Unprotected PC games | 3 |
| Creator / simulation / custom workloads | 2 |
| EMA veterans — separate postmortem track | 2 |

EMA-veteran postmortems are **never counted in the 8-studio adoption
denominator**; they are historical evidence, reported separately.

Engine-integration filter (replaces any licensing-based exclusion): *studios
must be willing and operationally able to maintain a source-engine fork* —
Unreal licensees can access and modify full C++ source via Epic's GitHub
program, so the real filter is willingness and build infrastructure, not
nominal source eligibility. Custom-engine studios pass by construction.

## Recruitment protocol (pre-registered)

- Contact **24–30 studios**. The 3/3/2 cohort quotas are **minimums** (8
  completions); up to **two overflow interviews** may be added, assigned to the
  cohort(s) with the worst response shortfall. Plus the 2 postmortems.
- Preserve the complete ledger: invitation, refusal, silence, completion — per
  studio, with dates. **Refusals and nonresponses are evidence** and appear in
  the M2 report row alongside completions.
- **One response per studio** counts toward willingness statistics (multiple
  attendees allowed; one recorded institutional answer).
- Record respondent authority for every answer: rendering engineer, technical
  director, production, or publisher — willingness stated without authority to
  commit is annotated as such.

## Outreach email (draft)

> Subject: 30-minute research conversation — heterogeneous multi-GPU on PC
>
> We are running a pre-implementation feasibility program for a Windows runtime
> that offloads individual render passes to a second, dissimilar GPU — no SLI,
> no NVLink, no driver hacks — offload happens only when supported by
> randomized evidence of a positive net margin. Before any product decision,
> we are
> interviewing a stratified sample of studios about whether the required
> integration (render-graph annotations on selected passes, per-title QA)
> could ever be worth it.
>
> This is research, not a sale: the program has explicit kill criteria, and
> "no studio would adopt this" is an answer we are equipped to accept and
> record. We'd value 30 minutes with a rendering lead or technical director.
> In return we'll share the program's measured feasibility evidence when it
> exists.

## Interview guide (structured, ~30 min)

1. What fraction of your PC players do you believe have a usable second GPU?
   What evidence would change that belief?
2. Your current per-title cost for a vendor-specific perf feature: engineer-
   weeks, QA-weeks, ongoing maintenance?
3. **(Unanchored first.)** "If a runtime required pass-level annotations on
   ~10 passes plus per-title QA on 2 GPU topologies — *what minimum measured
   player-visible benefit would justify that integration?*" Record the free
   answer verbatim. **Only afterwards** offer the standardized bands, defined
   as **median GPU-bound frame-time reduction at equal quality, with p99 no
   worse**: `<15% · 15–24% · 25–39% · ≥40% · never`.
4. Could your team maintain a source-engine fork (or are you custom-engine)?
   What does your build/rebase infrastructure look like across engine minors?
5. Which engine version(s) do you pin, and for how long after ship?
6. Who inside the studio would have to say yes (tech, production, publishing)?
   Who can say no?
7. How would your anti-cheat/publisher constraints interact with a signed,
   developer-integrated renderer module? (Recorded; fed to M5 context — not a
   feasibility verdict, which only the AC vendors can give.)
8. What happened the last time a vendor asked you to integrate a perf SDK —
   what made it succeed or die?
9. **Stage 1 (interview):** "Under stated evidence — [gain band from Q3] median
   frame-time improvement, p99 no worse, zero correctness errors, on two
   commodity heterogeneous systems, on a scene class matching your title —
   would your studio be *willing to evaluate* the SDK?" (Yes / no /
   conditions; recorded with respondent authority.)
10. Who else should we be talking to?

**Stage 2 (follow-up, after their internal consultation):** a signed
**conditional evaluation memorandum** — not solicited in the interview itself.

## Postmortem guide (EMA/mGPU veterans — separate track)

1. What did explicit multi-adapter actually cost to ship and keep working?
2. What broke most — drivers, QA matrix, player configs, or engine churn?
3. What was player uptake, and how did you measure it?
4. Knowing the ending: what would the technology have needed (technically or
   commercially) for you to do it again?
5. Does per-pass offload with a measured-decline scheduler change that
   calculus, or is the market answer independent of the mechanism?

## Conditional evaluation memorandum (skeleton — stage 2 only)

Non-binding; mutual NDA reference; and:

- Named **title or title class** and **engine version**.
- Named **internal technical owner** at the studio.
- **Anticipated evaluation-effort ceiling** (engineer-days; the memorandum is
  non-binding, so this is a planning figure, not a commitment).
- **Required evidence**: the G2 pack elements that trigger the evaluation
  (gain threshold, topology classes, scene class, correctness evidence).
- **Evaluation window** and a **sunset date** after which the memorandum
  lapses if the evidence has not been delivered.

## Consent, retention, confidentiality (stated before every interview)

- Recording only with explicit consent; notes otherwise. Retention: raw
  notes/recordings held by the program owner, deleted on request.
- Verbatim quotes only with named approval.
- **Anonymized aggregate answers** (cohort-level distributions of Q3/Q9) may
  appear in investor or studio-facing materials **only if the respondent
  consents to that use at interview time**; consent is recorded per studio.
- Studio identities in the G2 report are visible to the review board;
  external materials use cohort labels only.

## Evidence handling

The M2 row of the G2 report carries: the full recruitment ledger (invited /
refused / silent / completed, by cohort), the Q3 threshold distribution
(unanchored answers and banded answers separately), stage-1 willingness counts
with respondent authority, stage-2 memorandum count, and the explicit
kill-trigger evaluation at G3.
