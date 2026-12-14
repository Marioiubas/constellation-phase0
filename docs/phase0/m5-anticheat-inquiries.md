# M5 — Anti-Cheat Position Inquiries (v3; approved pending recipient selection)

Purpose: the market evidence pack's M5 line ([07-go-no-go.md](07-go-no-go.md)).
Findings bind **per architecture component**, not wholesale — a refusal of the
companion service or of out-of-band shader delivery eliminates that variant,
not the protected-title market. Nothing below is sent until the program owner
approves it and the submission routes below are secured.

## Submission routes (required — a generic unaffiliated inquiry is not evidence)

| Recipient | Route |
|---|---|
| Easy Anti-Cheat | Authenticated **Epic Developer Support**, from an EOS organization/product (configured via the EOS Developer Portal) or through a participating studio's account |
| BattlEye | Official developer/publisher integration contact (BattlEye expressly invites integration discussions), or a publisher's established channel |
| Publisher (owner-selected) | Their developer/technical certification channel |

**Silence rule:** "no authoritative answer" is recorded only after submission
through an authenticated developer/publisher route **plus two documented
follow-ups**. Silence to an unaffiliated cold inquiry is not evidence of
anything and is not recorded as such.

## Technical facts sheet (attached to every inquiry)

The runtime under evaluation:

- **In-build renderer module**: compiled and signed into the title's own build
  by the studio. Reproducible builds. **Attestation is described in terms of
  the shipped artifacts**: if the SDK is **statically linked**, there is no
  independent module identity — attestation applies to the **final title
  executable** through the vendor's existing title-build verification; if
  shipped as **separately loaded DLLs**, those DLL identities are offered for
  **private vendor attestation/allowlisting** (registered with the anti-cheat
  vendor directly, not published hashes). The linkage choice itself is
  submitted for guidance.
- **Companion process**: user-mode only, running **as the interactive user —
  never Administrator or LocalSystem**. It performs configuration, telemetry
  persistence, and profile management. It holds **no game-process handles, no
  debugging rights, and no memory access of any kind** to the title or any
  other process. Its network capability is **decomposable** and asked as two
  separate questions below (fully offline vs optional declared-endpoint
  access).
- **IPC**: authenticated, versioned channel between the title's own module and
  the companion (shared-memory section or named pipe — both designs submitted
  for guidance), with **restrictive ACLs** (interactive-user SID only) and
  **bounded, versioned schemas**. **No executable payload of any kind crosses
  the IPC channel.**
- **Network access**: the in-build module itself has **no network access**.
  The companion's outbound access (update checks and consent-gated telemetry
  over TLS to declared endpoints) is an **optional capability** — the SDK
  functions with a fully offline companion (Q2a) and adds outbound access only
  where permitted (Q2b).
- **Updates**: signed, versioned, **anti-rollback enforced** (monotonic version
  floor), revocable (revocation list honored before load). Two distinct
  update classes exist and are the subject of separate questions below.
- Not present anywhere: kernel-mode components, DLL injection, hooking of
  foreign processes, memory patching, modification of signed game binaries, or
  any interaction with titles that did not integrate the SDK.

(No middleware analogies are offered: the companion process and out-of-band
update channel make this architecture distinct, and the questions below are
asked on its own terms.)

## The questions (asked identically of each recipient)

> **Q1 — In-build module.** Is a signed, developer-integrated, in-build
> renderer module of this kind compatible with your integrity model for
> protected titles, and what registration/attestation would you require —
> for the statically-linked case (attestation of the final title executable)
> and for the separately-shipped-DLL case (private allowlisting of DLL
> identities with you directly)?
>
> **Q2a — Companion process (offline).** Is a user-mode companion process as
> described (interactive user, no game-process access, **no network access**)
> acceptable alongside a protected title?
>
> **Q2b — Companion outbound access.** If Q2a is acceptable: may the
> companion additionally hold **optional outbound access to declared
> endpoints** (TLS; update checks and consent-gated telemetry only)?
>
> **Q3 — IPC channel.** If Q2a is acceptable: which channel forms do you
> permit between the title's own module and the companion — shared-memory
> section, named pipe, either, or neither — and with what requirements?
>
> **Q4 — Out-of-band data profiles.** May **data-only scheduling profiles**
> (bounded, schema-validated configuration; no executable content) be
> delivered outside the title's patch pipeline, signature-verified by the
> in-build module before use?
>
> **Q5 — Out-of-band shader bytecode.** Separately: may **shader bytecode**
> (executable GPU content) be delivered out-of-band under the same signing,
> anti-rollback, and revocation regime — or must all executable content flow
> through the title's own patch pipeline and your module verification?

## Decision mapping (pre-registered — findings bind per component AND per vendor)

**Q1 (module) — per-vendor consequences; no vendor's answer binds another's
segment:**

| Finding | Consequence |
|---|---|
| EAC authoritatively prohibits Q1 | EAC-protected title segment excluded |
| BattlEye authoritatively prohibits Q1 | BattlEye-protected title segment excluded |
| Publisher authoritatively prohibits Q1 | That publisher's catalog excluded |
| All target vendors reject, **or** the surviving protected-title base falls below the M1 serviceable floor | **Global protected-title commercial scope killed** |

**Component findings (each applied within the answering vendor's segment
only):**

| Vendor finding | Binding consequence (that vendor's segment) |
|---|---|
| Companion process prohibited (Q2a) | Service-less / in-process configuration only |
| Outbound access prohibited (Q2b) | **Offline companion** — the companion survives without network |
| Shared memory prohibited, pipe permitted (Q3) | Pipe-only IPC |
| All protected-process IPC prohibited (Q3) | Title-patch-only static configuration |
| Out-of-band data profiles prohibited (Q4) | Profiles ship through title patches |
| Out-of-band shader bytecode prohibited (Q5) | Remove that capability; the base SDK survives |
| No authoritative answer (after authenticated route + 2 follow-ups) | That vendor's protected titles excluded from serviceable-market estimates until an answer exists |

**Response-type taxonomy (recorded with every answer):**

- **Authoritative incompatibility or certification prohibition** —
  authoritative integration/security staff explicitly state the architecture
  cannot be supported, or an authoritative certification policy prohibits it
  (a publisher policy prohibition triggers that publisher-catalog exclusion).
  This, and only this, triggers the exclusion rows above.
- **Declines to assess hypotheticals / requires an existing customer** —
  recorded as **unknown**, not rejection; the route condition is pursued (e.g.
  resubmission through a participating studio).
- **Requires publisher-sponsored submission** — a **route condition**, not an
  architectural refusal; resubmit through the sponsored route.

Conditions attached to any "yes" become §31 requirements verbatim.

## Draft letter (EAC / BattlEye variant)

> Subject: Compatibility inquiry — developer-integrated multi-GPU renderer SDK
>
> We are in pre-implementation research on a Windows SDK that lets a game
> studio offload selected render passes to a second GPU. Before committing
> engineering to protected-title support, we want your written guidance on
> which parts of our architecture are compatible with your integrity model —
> and we would rather hear "no" on a component now than discover it in the
> field.
>
> The attached facts sheet describes the architecture precisely; there is no
> kernel component and no injection of any kind, and titles that do not
> integrate the SDK are never touched. Our six questions are deliberately
> separable — [Q1, Q2a, Q2b, Q3, Q4, Q5] — because we will bind each answer to
> the matching component only, and each vendor's answer to that vendor's
> titles only: a "no" on outbound companion access yields an offline
> companion; a "no" on out-of-band shader delivery removes that capability;
> neither changes what we ask about the module itself.
>
> If any component is categorically unsupportable, that answer redirects our
> engineering within the month, and we would be grateful for it. If
> conditionally supportable, we would welcome the process — including
> artifact attestation/allowlisting, as applicable to the final executable or
> separately shipped DLLs, and hands-on verification in a developer sandbox
> title.

## Draft letter (publisher variant)

Same facts sheet; reframed: (1) would your certification process admit a title
shipping this SDK; (2) which of your anti-cheat/DRM vendors would need to clear
which components (Q1, Q2a, Q2b, Q3–Q5 enclosed); (3) what evidence bar
(performance, stability, support runbook) your technical certification applies.

## Evidence handling

The M5 row of the G2 report carries: per-recipient, per-question answers with
verbatim written responses attached, the applied decision-mapping rows, the
submission-route and follow-up log, and the resulting protected-title scope
statement.
