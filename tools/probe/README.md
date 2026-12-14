# constellation_probe (Phase 0 item 3) — v1.2

probe_version `constellation-probe/1.2.0` (bumped from 1.1.0 because the
canonical fixed-width hex emission and fatal hostname acquisition changed
the JSON contract; the validator pins exactly this string).

Windows-only topology probe. Authorized by phase0-execution-authorization-v1
(`topology_probe_implementation` / `topology_probe_execution`). First compile
happens on the bench — this tree has never been built on macOS by design, and
the board-required first Windows Release build/test is an open item until the
bench exists.

## Build (bench, VS2022 x64 Native Tools prompt)
    cmake -B build -S .
    cmake --build build --config Release
Links: dxgi d3d12 gdi32 setupapi cfgmgr32 user32 bcrypt advapi32. The
self-hash uses Windows CNG (BCrypt), not a hand-maintained primitive. Vulkan
correlation compiles only if the Vulkan SDK headers are on the include path;
otherwise the JSON says "vulkan headers not present at build time".

## Acceptance session usage (per bench)
The validator parses every JSON input strictly: duplicate keys at any
nesting level, NaN/Infinity/-Infinity and overflow-to-infinity numbers are
rejected (exit 2), and no output is ever serialized with non-finite numbers.

Captures are SESSION-BOUND: --json refuses to run without a session id and a
condition, and the JSON embeds session_id / condition / captured_utc /
host_name, the probe binary's own SHA-256, probe_version, and host.os_build
("<build>.<UBR>", e.g. "26200.9168"). The validator rejects swapped, stale,
cross-host, cross-session, cross-binary, cross-boot (LUID), or
wrong-probe-version capture pairs.

    constellation_probe --json probe_idle.json --session S2026-08-XX-A --condition idle
    <start the sanity workload (spinning-cube + copy loop)>
    constellation_probe --json probe_load.json --session S2026-08-XX-A --condition load
    constellation_probe --summary

The validator cross-checks the per-adapter PCI ID fields (vendor_id /
device_id / subsys_id / revision, fixed-width uppercase hex) against the
canonical hardware_identity grammar AND against the ruled card (DXGI
description pattern, vendor, device ID, subsystem vendor, VRAM band);
requires the PnP instance path and bridge chain to be canonical (immediate
parent a PCI bridge/root-port ID, exactly one PCI hop for CPU/package
attach) and bound across captures; enforces PCI address ranges, distinct
slots and buses, distinct immediate parents; validates all four link fields
(current + max gen/width) in BOTH captures — max must equal the card's own
Link Capabilities; integrated (UMA) adapters may report all four as -1 only
together. Only a real WARP record (VEN_1414/DEV_008C, no evidence) may be
software-flagged, and at most one. Operator artifact hashes must be distinct,
non-empty-input, non-placeholder digests; GPU serials may never be plaintext
no-value markers. The probe binary's SHA-256 must be PINNED on the
validator command line (`--expected-probe-sha256 <hash>`) from the bench's
`Get-FileHash` cross-check — the captures' self-hash must equal it.

    python tools/observed_manifest.py --bench LAB-A --probe-idle probe_idle.json \
        --probe-load probe_load.json --operator operator.json \
        --expected-probe-sha256 <Get-FileHash of constellation_probe.exe> \
        --out observed.json

Then: fill the operator file (tools/observed_manifest.py
--emit-operator-template LAB-A) — every contract field populated or an
explicit structured N/A where the bench-specific contract allows it; GPU
serials are an identity-keyed mapping with N/A only for integrated (UMA)
adapters — and run the validator. Its PASS is necessary but not sufficient:
independent conformance review is a separate human step, and no probe output
receives topology acceptance or G1 credit by itself.

## Drift checking (moved OUT of this binary)
The former in-binary --verify text scan was fail-open (board ruling) and was
REMOVED; the flags now exit nonzero with a pointer. Use the parsing validator:

    python tools/observed_manifest.py --drift-topology baseline.json current.json

It parses both files, enforces schema and identity uniqueness (LUIDs,
hardware identities, PnP instance paths), and compares the stable
(hardware_identity, instance_id) tuples. LUIDs are validated for uniqueness
but never compared across captures (they are per-boot). This remains
TOPOLOGY-ONLY drift detection: it cannot detect replacement by an
identical-model card; serial verification lives in the observed manifest via
operator-recorded serials.

## Source-freeze evidence (run before any bench session)
    python3 tests/test_observed_manifest.py     # every fail-open case as a regression
    python3 tests/raw_json_sweep.py             # raw-byte parser sweep: must report 0 violations

## Bench acceptance checklist for the binary itself (board-required)
1. Release build succeeds under /W4 /permissive-.
2. Probe self-hash (probe_binary_sha256) equals
   `Get-FileHash -Algorithm SHA256` over the same .exe.
3. `--json` to an unwritable path returns nonzero.
4. `--json` without --session/--condition returns nonzero.
5. Zero-hardware-adapter enumeration returns nonzero (verifiable only by
   inspection on a real bench).
6. `--verify` / `--drift-topology` return nonzero and never print PASS.
7. Hostname acquisition failure is fatal (exit 5): the probe never emits a
   shared fallback string ("unknown") that two captures could match on.

## v1 scope decisions (recorded)
- Link state via PCI DEVPKEYs (vendor-neutral; covers NVIDIA and AMD).
- NVML corroboration and CUDA enumeration deferred; JSON marks CUDA "deferred".
- Bridge chains recorded verbatim; CPU-vs-chipset classification is the
  independent reviewer's call, entered in the operator file — and the
  validator only accepts a classification when the probe resolved PCI data
  and recorded a canonical chain of the ruled PCI hop count in BOTH captures.
