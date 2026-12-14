#!/usr/bin/env python3
"""Observed-manifest assembler/validator for LAB-A / LAB-B acceptance (v3).

What the validator enforces (every item is fail-closed and has a negative
regression in tests/test_observed_manifest.py):
 - Probe captures: schema + pinned probe_version; probe binary SHA-256 is a
   string, identical across captures, and equal to the hash PINNED on the
   command line (--expected-probe-sha256, from the bench's Get-FileHash
   cross-check; hex case is not semantic and is normalized); host.os_build
   equals the pinned OS and the operator record; session binding (same
   session_id/host, condition tags, canonical zero-padded UTC timestamps,
   idle strictly before load, <= 24 h span, assembly before idle); host
   block identical across captures.
 - Adapters: list of objects; exactly the ruled count of hardware adapters;
   software_adapter flags boolean and only real WARP (VEN_1414/DEV_008C at
   0.0.0, no PCI/link/VRAM/display/D3D12 evidence, strict types) may be
   software-flagged, with the software-adapter set bound across captures;
   luid / hardware_identity / pci.instance_id canonical, grammar-checked
   (no zero/all-ones LUIDs) and pairwise distinct (LUIDs across ALL
   adapters); the four PCI ID fields present and equal to the identity's
   canonical forms; the instance path's IDs equal the identity's; the
   identity's @bus.device.function equals the strict-integer PCI fields, in
   range, never 0.0.0, pairwise distinct with distinct buses; bridge chain
   = canonical PnP instance IDs, no duplicates, the immediate parent a
   canonical PCI bridge/root-port ID (never the adapter itself or another
   adapter), PCI hops contiguous from the endpoint, exactly one PCI hop for
   CPU/package attach, immediate parents distinct across adapters
   (case-insensitively); model binding per ruled card: DXGI description
   pattern, vendor_id, device_id, subsystem vendor, dedicated VRAM within
   the SKU's band, UMD version grammar; link fields (cur+max gen/width)
   strict and plausible in BOTH captures with max = the card's Link
   Capabilities (UMA: all -1 accepted only together, shape bound across
   captures); idle width <= load width; negotiated link under load equals
   the ruling; primary owns the 3840x2160@144 path in both captures with
   well-formed, duplicate-free display entries; secondary headless; UMA in
   both directions; same-boot consistency: the complete per-adapter tuple
   equal between idle and load.
 - Operator record: bench binding; every contract field populated or a
   structured N/A only where the (bench-specific) contract allows it; text
   fields printable ASCII with plaintext no-value markers rejected; version
   fields start with a digit; controlled enums; artifact hashes valid,
   pairwise distinct, never the empty-input digest or a low-entropy
   placeholder, and distinct from the probe hash; attestations: forbidden
   slots True, LAB-A's occupied PCIEX16_G5_2 False; reviewer attach
   classification keyed exactly by the observed identities and accepted
   only with resolved PCI + a canonical chain of the ruled hop count;
   identity-keyed GPU serials (N/A only for the ruled integrated adapter,
   canonical strings, no plaintext N/A, not equal to any other recorded
   serial, case-insensitively unique); pinned OS; sanity verdicts.

Explicit scope decisions (recorded so they are reviewable, not implicit):
 - system_state values are RECORDED under controlled enums, not pinned; the
   board has not ruled required states. VRR is attested because the probe
   cannot observe it.
 - Chipset-bridge IDs are not recognized mechanically; the attach class is
   the reviewer's call, gated by the physically grounded hop count.
 - SUBSYS device bits, REV, and instance-path tails are consistency-bound
   (identity == fields == instance path, identical across captures) but not
   pinned: the build manifest does not list them.
 - An artifact hash cannot be verified without the artifact bytes; entropy
   and distinctness checks reject placeholders only.
 - A fully self-consistent fabrication of both captures is undetectable by
   any parser; physical truth is anchored by serials, photos and review.

Hash convention: `canonical_payload_sha256` is computed over the manifest
JSON (indent=1, sort_keys=True) with that field set to null; a detached
`<out>.sha256` carries the hash of the FINAL bytes on disk. `--check <file>`
verifies both. `--drift-topology A B` compares two captures' stable identity
tuples after the same structural validation (LUIDs are per-boot and never
compared across captures).

This tool's PASS is necessary but NOT sufficient for
TOPOLOGY_ACCEPTED_G1_READY: independent conformance review is a separate
human step, and planned values are never treated as observed.
"""

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timedelta

MANIFEST_ID = "phase0-lab-a-lab-b-build-v1"
PROBE_SCHEMA = "constellation-topology-probe/1"
# 1.2.0: canonical fixed-width hex emission + fatal hostname; the validator
# pin, the C++ kProbeVersion and the README must all carry the same string.
EXPECTED_PROBE_VERSION = "constellation-probe/1.2.0"
# All format patterns are UNANCHORED and used with fullmatch(): with
# match() + "$", Python lets "$" match before a trailing newline.
SHA_RE = re.compile(r"[0-9a-f]{64}")
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
MIN_DISTINCT_NIBBLES = 7
IDENTITY_RE = re.compile(r"[!-~]+")
TEXT_RE = re.compile(r"[ -~]+")
VER_RE = re.compile(r"[0-9][0-9A-Za-z._-]*")
UTC_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
NA_LITERALS = {"na", "n/a", "n.a.", "na.", "unknown", "none", "null", "tbd",
               "todo", "pending", "not recorded", "see photo", "see-photo",
               "?", "-", "0", ""}
# Canonical grammars exactly as the probe formats them. The slot suffix
# forbids leading zeros ("@01.0.0" is not how %u prints 1).
HW_ID_RE = re.compile(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})"
                      r"&SUBSYS_([0-9A-F]{8})&REV_([0-9A-F]{2})"
                      r"@(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]?)\.([0-7])")
LUID_RE = re.compile(r"0x[0-9A-F]{16}")
LUID_IMPOSSIBLE = {"0x0000000000000000", "0xFFFFFFFFFFFFFFFF"}
# Windows PCI enumerator instance path: IDs uppercase, instance-specific
# tail hex digits and '&' (Windows stores the tail in either case).
# Tail = hex groups joined by single '&' (no leading/trailing/double '&',
# bounded): "<parent>&" must not pass as a distinct port (adversarial find).
PNP_TAIL = r"[0-9A-Fa-f]{1,32}(?:&[0-9A-Fa-f]{1,32}){0,8}"
PCI_PATH = (r"PCI\\VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})"
            r"&SUBSYS_([0-9A-F]{8})&REV_([0-9A-F]{2})\\" + PNP_TAIL)
INSTANCE_RE = re.compile(PCI_PATH)
BRIDGE_RE = re.compile(PCI_PATH)       # CM_Get_Parent of a PCI endpoint
# PnP instance IDs: uppercase enumerator, then '\\'-separated segments of
# [0-9A-Za-z_] tokens joined by single '&' — no junk, no empty segments.
CHAIN_ELEM_RE = re.compile(r"[A-Z0-9_]+(?:\\[0-9A-Za-z_]+(?:&[0-9A-Za-z_]+)*)+")
ACPI_ROOT_RE = re.compile(r"ACPI\\PNP0A0[38]\\[0-9A-Za-z&]+")
MAX_CHAIN_LEN = 16
MAX_JSON_DEPTH = 64
PCI_RANGES = dict(bus=(0, 255), device=(0, 31), function=(0, 7))
LINK_GENS = range(1, 7)
LINK_WIDTHS = {1, 2, 4, 8, 12, 16, 32}
LINK_FIELDS = ("cur_speed_gen", "cur_width", "max_speed_gen", "max_width")
PCI_ID_FIELDS = ("vendor_id", "device_id", "subsys_id", "revision")
WARP_DESCRIPTION = "Microsoft Basic Render Driver"
WARP_VENDOR_ID, WARP_DEVICE_ID = "0x1414", "0x008C"
UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"
SESSION_MAX_SPAN = timedelta(hours=24)

PINNED_OS = dict(edition="Windows 11 Pro", version="25H2",
                 build="26200.9168", required_update="KB5121003")
PRIMARY_DISPLAY = dict(width=3840, height=2160, refresh_hz=144.0, tol_hz=1.0)

# Per ruled card. Device IDs and subsystem vendors are pinned from public PCI
# ID registries for the exact SKUs in the build manifest (RTX 5070 GB205 =
# 2F04, NVIDIA FE subsystem vendor 10DE; RTX 4060 Ti 16GB AD106 = 2805 — the
# 8GB SKU is 2803 and is NOT accepted — ASUS subsystem vendor 1043; RX 7600
# XT Navi 33 = 7480, Sapphire 1DA2; Radeon 780M Phoenix = 15BF). DXGI
# descriptions are the driver-reported names. VRAM bands bracket the SKU's
# DXGI-reported dedicated memory. A mismatch on first power-on fails closed
# and is reconciled through an errata entry, never by widening silently.
RULES = {
    "LAB-A": dict(
        adapters=[
            dict(match="RTX 5070", description_re=r"NVIDIA GeForce RTX 5070",
                 vendor_id="0x10DE", device_ids={"0x2F04"},
                 subsys_vendor="10DE", vram_band=(11000, 12500),
                 load_gen=5, load_width=8, max_gen=5, max_width=16,
                 attach="cpu", pci_hops=1, display_required=True),
            dict(match="RTX 4060 Ti",
                 description_re=r"NVIDIA GeForce RTX 4060 Ti",
                 vendor_id="0x10DE", device_ids={"0x2805"},
                 subsys_vendor="1043", vram_band=(15000, 16500),
                 load_gen=4, load_width=8, max_gen=4, max_width=8,
                 attach="cpu", pci_hops=1, display_required=False),
        ],
        adapter_count=2,
        forbidden_attestations=["m2_2_empty", "pciex16_g4_3_empty", "no_risers"],
        occupied_attestations=["pciex16_g5_2_empty"],
    ),
    "LAB-B": dict(
        adapters=[
            dict(match="7600 XT",
                 description_re=r"(AMD )?Radeon(\(TM\))? RX 7600 XT",
                 vendor_id="0x1002", device_ids={"0x7480"},
                 subsys_vendor="1DA2", vram_band=(15000, 16500),
                 load_gen=4, load_width=8, max_gen=4, max_width=8,
                 attach="cpu", pci_hops=1, display_required=True),
            dict(match="780M",
                 description_re=r"(AMD )?Radeon(\(TM\))? 780M Graphics",
                 vendor_id="0x1002", device_ids={"0x15BF"},
                 subsys_vendor=None, vram_band=(0, 16384),
                 load_gen=None, load_width=None, max_gen=None,
                 max_width=None, attach="package", pci_hops=1,
                 display_required=False, expect_uma=True),
        ],
        adapter_count=2,
        forbidden_attestations=["m2_2_empty", "pciex16_g5_2_empty",
                                "pciex16_g4_3_empty", "no_risers"],
        occupied_attestations=[],
    ),
}

ENUMS = {
    "system_state.resizable_bar_state": {"enabled", "disabled"},
    "system_state.hags_state": {"on", "off"},
    "system_state.vbs_hvci_state": {"enabled", "disabled"},
    "system_state.vrr_state": {"enabled", "disabled"},
    "sanity.spinning_cube_copy_loop_result": {"pass", "fail"},
    "sanity.gpu_clock_band": {"within historical band",
                              "outside historical band"},
}

OPERATOR_CONTRACT = {
    "identity.bench_asset_tag": "str",
    "identity.assembler": "str",
    "identity.assembly_completed_utc": "utc",
    "identity.chassis_serial": "str",
    "identity.motherboard_serial": "str",
    "identity.cpu_serial_or_batch": "str",
    "identity.psu_serial": "str",
    "firmware.bios_version": "str",
    "firmware.bios_image_sha256": "sha",
    "firmware.settings_export_or_photos_sha256": "sha",
    "operating_system.edition": "str",
    "operating_system.version": "str",
    "operating_system.build": "str",
    "operating_system.installed_updates": "str_list",
    "operating_system.system_image_sha256": "sha",
    "reviewer_classification.board_block_diagram_sha256": "sha",
    "reviewer_classification.physical_population_photo_sha256": "sha",
    "system_state.resizable_bar_state": "enum",
    "system_state.hags_state": "enum",
    "system_state.vbs_hvci_state": "enum",
    "system_state.vrr_state": "enum",
    "software_fingerprint.nvidia_driver": "ver?",
    "software_fingerprint.amd_driver": "ver?",
    "software_fingerprint.directx_agility_sdk": "ver",
    "software_fingerprint.dxc": "ver",
    "software_fingerprint.pix": "ver",
    "software_fingerprint.presentmon": "ver",
    "software_fingerprint.gpuview_wpr": "ver",
    "software_fingerprint.hwinfo64": "ver",
    "sanity.spinning_cube_copy_loop_result": "enum",
    "sanity.gpu_clock_band": "enum",
    "sanity.thermal_throttle_observed": "bool",
    "sanity.device_removal_or_validation_error": "bool",
}
SHA_FIELDS = [k for k, v in OPERATOR_CONTRACT.items() if v == "sha"]
OTHER_SERIAL_FIELDS = ("identity.chassis_serial", "identity.motherboard_serial",
                       "identity.psu_serial", "identity.cpu_serial_or_batch")

DRIVER_POLICY = {
    "LAB-A": {"software_fingerprint.nvidia_driver": "ver",
              "software_fingerprint.amd_driver": "ver?"},
    "LAB-B": {"software_fingerprint.nvidia_driver": "ver?",
              "software_fingerprint.amd_driver": "ver"},
}

OPERATOR_TEMPLATE = {
    "bench": None,
    "identity": {**{k.split(".", 1)[1]: None for k in OPERATOR_CONTRACT
                    if k.startswith("identity.")},
                 "gpu_serials": {}},
    "firmware": {k.split(".", 1)[1]: None
                 for k in OPERATOR_CONTRACT if k.startswith("firmware.")},
    "operating_system": {k.split(".", 1)[1]: ([] if "updates" in k else None)
                         for k in OPERATOR_CONTRACT
                         if k.startswith("operating_system.")},
    "reviewer_classification": {
        "note": ("Per hardware_identity from the probe JSON: the INDEPENDENT "
                 "reviewer classifies each adapter's attach point after "
                 "reading the recorded parent_bridge_chain. Classification is "
                 "only accepted when the probe resolved PCI data and recorded "
                 "a canonical chain with the ruled hop count, and the key set "
                 "must equal the observed identities. 'cpu' | 'chipset' | "
                 "'package'."),
        "attach_by_identity": {},
        "board_block_diagram_sha256": None,
        "physical_population_photo_sha256": None,
    },
    "attestations": {"m2_2_empty": None, "pciex16_g5_2_empty": None,
                     "pciex16_g4_3_empty": None, "no_risers": None},
    "system_state": {k.split(".", 1)[1]: None for k in OPERATOR_CONTRACT
                     if k.startswith("system_state.")},
    "software_fingerprint": {k.split(".", 1)[1]: None
                             for k in OPERATOR_CONTRACT
                             if k.startswith("software_fingerprint.")},
    "sanity": {k.split(".", 1)[1]: None
               for k in OPERATOR_CONTRACT if k.startswith("sanity.")},
    "_conventions": {
        "structured_na": {"na": "<reason this field cannot apply>"},
        "gpu_serials": {"<hardware_identity>": {"serial": "<physical serial>"},
                        "<integrated adapter identity>":
                            {"na": "integrated; CPU batch recorded"}},
        "note": "Every contract field must be populated or carry an explicit "
                "structured N/A where the contract marks the field N/A-able. "
                "gpu_serials needs exactly one entry per observed adapter; "
                "N/A is accepted only for the ruled integrated adapter and "
                "only in structured form. Every SHA-256 must be the hash of "
                "ITS artifact — identical, empty-input or placeholder hashes "
                "are rejected.",
    },
}


# ------------------------------------------------------------------ helpers

def is_na(v):
    return (isinstance(v, dict) and set(v) == {"na"}
            and kind_ok(v["na"], "str"))


def get_path(obj, path):
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None, False
        cur = cur[part]
    return cur, True


def hkey(v):
    # Hashable stand-in for set membership over possibly-corrupt JSON.
    return v if isinstance(v, (str, int, float, bool, type(None))) \
        else "!" + repr(v)


def parse_utc(s):
    if not isinstance(s, str) or not UTC_RE.fullmatch(s):
        return None      # canonical zero-padded form only (probe strftime)
    try:
        return datetime.strptime(s, UTC_FMT)
    except ValueError:
        return None


def kind_ok(v, kind, path=None):
    if kind == "str":
        return (isinstance(v, str) and bool(TEXT_RE.fullmatch(v))
                and v.strip() != ""
                and v.strip().casefold() not in NA_LITERALS)
    if kind == "ver":
        return (isinstance(v, str) and bool(VER_RE.fullmatch(v))
                and v.casefold() not in NA_LITERALS)
    if kind == "sha":
        return isinstance(v, str) and bool(SHA_RE.fullmatch(v))
    if kind == "bool":
        return isinstance(v, bool)
    if kind == "str_list":
        return (isinstance(v, list) and len(v) > 0
                and all(isinstance(x, str) and TEXT_RE.fullmatch(x)
                        and x.strip() for x in v))
    if kind == "utc":
        return parse_utc(v) is not None
    if kind == "enum":
        return isinstance(v, str) and v in ENUMS.get(path, ())
    return False


def hash_plausible(h):
    # Syntax, not the empty-input digest (a zero-byte "artifact"), and not a
    # low-entropy placeholder ("0"*64, "deadbeef"*8, "ab"*32).
    return (isinstance(h, str) and bool(SHA_RE.fullmatch(h))
            and h != EMPTY_SHA256 and len(set(h)) >= MIN_DISTINCT_NIBBLES)


def all_adapters(probe):
    ads = probe.get("adapters")
    return [a for a in ads if isinstance(a, dict)] \
        if isinstance(ads, list) else []


def hw_adapters(probe):
    return [a for a in all_adapters(probe)
            if not a.get("software_adapter", False)]


def soft_adapters(probe):
    return [a for a in all_adapters(probe) if a.get("software_adapter")]


def pci_of(a):
    p = a.get("pci")
    return p if isinstance(p, dict) else {}


def d12_of(a):
    d = a.get("d3d12")
    return d if isinstance(d, dict) else {}


def link_of(a):
    l = pci_of(a).get("link")
    return l if isinstance(l, dict) else {}


def host_of(probe):
    h = probe.get("host")
    return h if isinstance(h, dict) else {}


def sect(op, name):
    v = op.get(name)
    return v if isinstance(v, dict) else {}


def strict_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def chain_of(a):
    c = pci_of(a).get("parent_bridge_chain")
    return c if isinstance(c, list) else None


def pci_hops(chain):
    return sum(1 for x in chain if isinstance(x, str)
               and x.startswith("PCI\\VEN_"))


def chain_shape_ok(chain):
    # Canonical PnP instance IDs, no duplicates, immediate parent a canonical
    # PCI bridge/root-port ID (CM_Get_Parent of a PCI endpoint is always a
    # PCI node), PCI hops contiguous from the endpoint and followed by the
    # ACPI root bus. Cosmetic variants (case, extra backslashes) fail.
    if not (isinstance(chain, list) and 2 <= len(chain) <= MAX_CHAIN_LEN):
        return False
    if not all(isinstance(x, str) and CHAIN_ELEM_RE.fullmatch(x)
               for x in chain):
        return False
    if len({x.casefold() for x in chain}) != len(chain):
        return False
    hops = pci_hops(chain)
    if hops < 1 or not BRIDGE_RE.fullmatch(chain[0]):
        return False
    if not all(BRIDGE_RE.fullmatch(x) for x in chain[:hops]):
        return False
    if hops >= len(chain) or any(x.startswith("PCI\\") for x in chain[hops:]):
        return False
    return bool(ACPI_ROOT_RE.fullmatch(chain[hops]))


def parse_hw_identity(s):
    m = HW_ID_RE.fullmatch(s) if isinstance(s, str) else None
    if not m:
        return None
    ven, dev, sub, rev, bus, device, fn = m.groups()
    return dict(vendor_id="0x" + ven, device_id="0x" + dev,
                subsys_id="0x" + sub, revision="0x" + rev,
                subsys_vendor=sub[4:], bus=int(bus), device=int(device),
                function=int(fn))


def bdf_of(a):
    p = pci_of(a)
    return tuple(hkey(p.get(k)) for k in ("bus", "device", "function"))


def link_plausible(lv):
    return (all(strict_int(v) for v in lv.values())
            and lv["cur_speed_gen"] in LINK_GENS
            and lv["max_speed_gen"] in LINK_GENS
            and lv["cur_width"] in LINK_WIDTHS
            and lv["max_width"] in LINK_WIDTHS
            and lv["cur_speed_gen"] <= lv["max_speed_gen"]
            and lv["cur_width"] <= lv["max_width"])


def warp_like(a):
    # Real WARP as the probe emits it: VEN_1414/DEV_008C at 0.0.0, D3D12
    # device never created (uma/tiers -1, levels "unavailable"), QueryPci
    # skipped (unresolved, bdf 0, link -1), no VRAM, no displays. Strict
    # types throughout; a real GPU relabeled "WARP" fails.
    parsed = parse_hw_identity(a.get("hardware_identity"))
    lv = {k: link_of(a).get(k) for k in LINK_FIELDS}
    d12 = d12_of(a)
    return (a.get("description") == WARP_DESCRIPTION
            and a.get("vendor_id") == WARP_VENDOR_ID
            and a.get("device_id") == WARP_DEVICE_ID
            and parsed is not None
            and (parsed["vendor_id"], parsed["device_id"])
            == (WARP_VENDOR_ID, WARP_DEVICE_ID)
            and (parsed["bus"], parsed["device"], parsed["function"])
            == (0, 0, 0)
            and bdf_of(a) == (0, 0, 0)
            and all(strict_int(v) for v in bdf_of(a))
            and pci_of(a).get("resolved") is False
            and pci_of(a).get("instance_id") == ""
            and pci_of(a).get("parent_bridge_chain") == []
            and a.get("displays") == []
            and strict_int(a.get("dedicated_vram_mb"))
            and a.get("dedicated_vram_mb") == 0
            and all(strict_int(v) and v == -1 for v in lv.values())
            and all(strict_int(d12.get(k)) and d12.get(k) == -1
                    for k in ("uma", "cache_coherent_uma", "raytracing_tier",
                              "mesh_shader_tier",
                              "cross_adapter_row_major_texture_supported"))
            and d12.get("feature_level") == "unavailable"
            and d12.get("shader_model") == "unavailable"
            and isinstance(a.get("luid"), str)
            and bool(LUID_RE.fullmatch(a["luid"])))


def find_adapter(adapters, needle):
    hits = [a for a in adapters
            if isinstance(a.get("description"), str)
            and needle.lower() in a["description"].lower()]
    return hits[0] if len(hits) == 1 else None


def identity_tuple(a):
    return (hkey(a.get("luid")), hkey(a.get("hardware_identity")),
            hkey(pci_of(a).get("instance_id")))


def same_boot_tuple(a):
    # Everything the probe emits deterministically for one boot and one
    # physical configuration; must be identical between idle and load.
    chain = chain_of(a)
    return (identity_tuple(a), hkey(a.get("description")),
            tuple(hkey(a.get(k)) for k in PCI_ID_FIELDS),
            tuple(chain) if chain is not None else "!nochain",
            hkey(a.get("dedicated_vram_mb")), hkey(a.get("umd_version")),
            hkey(d12_of(a).get("uma")),
            hkey(link_of(a).get("max_speed_gen")),
            hkey(link_of(a).get("max_width")),
            "!" + safe_dumps(a.get("displays")))


def sort_safe(items):
    return sorted(items, key=repr)


def display_ok(d):
    if not isinstance(d, dict) or set(d) != {"width", "height", "refresh_hz"}:
        return False
    w, h, r = d["width"], d["height"], d["refresh_hz"]
    return (strict_int(w) and strict_int(h)
            and isinstance(r, (int, float)) and not isinstance(r, bool)
            and 0 < w <= 16384 and 0 < h <= 16384 and 0 < r <= 1000)


def display_matches_primary(d):
    return (display_ok(d) and d["width"] == PRIMARY_DISPLAY["width"]
            and d["height"] == PRIMARY_DISPLAY["height"]
            and abs(float(d["refresh_hz"]) - PRIMARY_DISPLAY["refresh_hz"])
            <= PRIMARY_DISPLAY["tol_hz"])


def displays_well_formed(displays):
    # The list-of-objects invariant applied to displays: corrupt or
    # duplicate entries are not silently discarded.
    return (isinstance(displays, list) and all(display_ok(d) for d in displays)
            and len({json.dumps(d, sort_keys=True, allow_nan=False)
                     for d in displays})
            == len(displays))


def serial_ok(s, others):
    return (isinstance(s, str) and bool(IDENTITY_RE.fullmatch(s))
            and s.strip().casefold() not in NA_LITERALS
            and s.casefold() not in others)


# ----------------------------------------------------------------- validate

def validate(bench, idle, load, op, expected_probe_sha256=None):
    """Returns (report_rows, all_pass)."""
    rules = RULES[bench]
    rows = []

    def check(name, ok, detail):
        # A (observed, expectation) tuple is verdict-gated: PASS rows carry
        # only the neutral observation; FAIL rows add the expectation.
        # Details that echo operator/probe free text are quoted verbatim
        # inside <...>; the wording invariant covers the validator's own
        # text, not what an operator typed.
        if isinstance(detail, tuple) and len(detail) == 2:
            observed, expectation = detail
            detail = observed if ok else f"{observed} — expected {expectation}"
        rows.append((name, "PASS" if ok else "FAIL", str(detail)))

    contract = dict(OPERATOR_CONTRACT)
    contract.update(DRIVER_POLICY[bench])

    check("operator bench matches --bench", op.get("bench") == bench,
          f"operator says {op.get('bench')!r}, CLI says {bench!r}")
    for name, doc in (("idle", idle), ("load", load), ("operator", op)):
        bad = nonfinite_path(doc)
        check(f"JSON numbers finite ({name})", bad is None,
              "all finite" if bad is None else f"non-finite number at {bad}")
        bad = bad_string_path(doc)
        check(f"JSON strings free of control/surrogate characters ({name})",
              bad is None,
              "clean" if bad is None else f"control/surrogate at {bad}")

    # --- probe schema, version, host, session binding
    sessions = {}
    for probe, tag in ((idle, "idle"), (load, "load")):
        check(f"probe schema ({tag})", probe.get("schema") == PROBE_SCHEMA,
              probe.get("schema"))
        check(f"expected probe version ({tag})",
              probe.get("probe_version") == EXPECTED_PROBE_VERSION,
              (f"{probe.get('probe_version')!r}",
               f"{EXPECTED_PROBE_VERSION!r}"))
        hb = host_of(probe).get("os_build")
        check(f"probe host os_build matches pinned build ({tag})",
              hb == PINNED_OS["build"], hb)
        s = probe.get("session")
        s = s if isinstance(s, dict) else {}
        ok_fields = (kind_ok(s.get("session_id"), "str")
                     and s.get("condition") in ("idle", "load")
                     and parse_utc(s.get("captured_utc")) is not None
                     and kind_ok(s.get("host_name"), "str"))
        check(f"session block present ({tag})", ok_fields,
              f"session=<{s!r}>")
        check(f"condition binding ({tag})", s.get("condition") == tag,
              (f"capture labeled {s.get('condition')!r}", f"{tag!r}"))
        pbs = probe.get("probe_binary_sha256")
        check(f"probe binary hash present ({tag})", hash_plausible(pbs), pbs)
        sessions[tag] = s
    check("identical probe version across captures",
          idle.get("probe_version") == load.get("probe_version"),
          f"{idle.get('probe_version')!r} vs {load.get('probe_version')!r}")
    check("probe os_build matches operator record",
          host_of(load).get("os_build")
          == sect(op, "operating_system").get("build"),
          f"probe {host_of(load).get('os_build')!r} vs operator "
          f"{sect(op, 'operating_system').get('build')!r}")
    check("probe binary hash pinned",
          hash_plausible(expected_probe_sha256)
          and idle.get("probe_binary_sha256") == expected_probe_sha256
          and load.get("probe_binary_sha256") == expected_probe_sha256,
          (f"pinned {str(expected_probe_sha256)[:16]}…",
           "captures' self-hash equal to the --expected-probe-sha256 value "
           "recorded from the bench Get-FileHash cross-check"))
    check("host block identical across captures",
          isinstance(idle.get("host"), dict)
          and idle.get("host") == load.get("host"),
          f"{idle.get('host')!r} vs {load.get('host')!r}")

    if sessions.get("idle") and sessions.get("load"):
        si, sl = sessions["idle"], sessions["load"]
        check("same acceptance session",
              si.get("session_id") == sl.get("session_id"),
              f"{si.get('session_id')} vs {sl.get('session_id')}")
        check("same host", si.get("host_name") == sl.get("host_name"),
              f"{si.get('host_name')} vs {sl.get('host_name')}")
        same_bin = (idle.get("probe_binary_sha256")
                    == load.get("probe_binary_sha256"))
        check("same probe binary", same_bin,
              "identical" if same_bin else
              f"{str(idle.get('probe_binary_sha256'))[:16]} vs "
              f"{str(load.get('probe_binary_sha256'))[:16]}")
        ti = parse_utc(si.get("captured_utc"))
        tl = parse_utc(sl.get("captured_utc"))
        asm = parse_utc(get_path(op, "identity.assembly_completed_utc")[0])
        if ti and tl:
            check("idle captured before load", ti < tl,
                  (f"{ti} vs {tl}", "idle strictly earlier than load"))
            check("captures within session window",
                  abs(tl - ti) <= SESSION_MAX_SPAN, f"span {tl - ti}")
            check("assembly precedes captures", asm is not None and asm < ti,
                  (f"assembly {asm}, idle {ti}",
                   "assembly strictly earlier than the idle capture"))

    # --- per-capture structure (BOTH captures)
    for tag, probe in (("idle", idle), ("load", load)):
        raw = probe.get("adapters")
        check(f"adapters is a list of objects ({tag})",
              isinstance(raw, list)
              and all(isinstance(a, dict) for a in raw),
              raw if not isinstance(raw, list)
              else [type(a).__name__ for a in raw])
        ads = hw_adapters(probe)
        check(f"distinct hardware adapters ({tag})",
              len(ads) == rules["adapter_count"],
              (f"found {len(ads)}", f"{rules['adapter_count']}"))
        check(f"software_adapter flags are booleans ({tag})",
              all(isinstance(a.get("software_adapter", False), bool)
                  for a in all_adapters(probe)),
              [a.get("software_adapter") for a in all_adapters(probe)])
        soft = soft_adapters(probe)
        check(f"at most one software adapter ({tag})", len(soft) <= 1,
              (f"{len(soft)} software-flagged record(s)",
               "at most one (WARP)"))
        check(f"software adapters are WARP-only, no hardware evidence ({tag})",
              all(warp_like(a) for a in soft),
              [a.get("description") for a in soft] or "none present")
        # LUIDs are unique across ALL adapters (WARP included).
        luids = [hkey(a.get("luid")) for a in all_adapters(probe)]
        check(f"unique canonical luid ({tag})",
              all(isinstance(v, str) and LUID_RE.fullmatch(v)
                  and v not in LUID_IMPOSSIBLE for v in luids)
              and len(set(luids)) == len(luids),
              (f"{luids}", "0x + 16 uppercase hex, not all-zero/all-ones, "
                         "pairwise distinct across all adapters"))
        for field, vals in (
                ("hardware_identity",
                 [hkey(a.get("hardware_identity")) for a in ads]),
                ("pci.instance_id",
                 [hkey(pci_of(a).get("instance_id")) for a in ads])):
            ok = (all(isinstance(v, str) and IDENTITY_RE.fullmatch(v)
                      for v in vals)
                  and len({str(v).casefold() for v in vals}) == len(vals))
            check(f"unique canonical {field} ({tag})", ok,
                  (f"{vals}", "printable ASCII, no whitespace, pairwise "
                              "distinct case-insensitively"))
        bdfs = [bdf_of(a) for a in ads]
        buses = [b[0] for b in bdfs]
        check(f"distinct pci b.d.f, never 0.0.0 ({tag})",
              len(set(bdfs)) == len(bdfs) and (0, 0, 0) not in bdfs
              and len(set(buses)) == len(buses),
              (f"{bdfs}", "pairwise distinct, distinct buses, not 0.0.0"))
        parents = [(chain_of(a) or [None])[0] for a in ads]
        pkeys = [p.casefold() if isinstance(p, str) else hkey(p)
                 for p in parents]
        inst_keys = {str(hkey(pci_of(a).get("instance_id"))).casefold()
                     for a in ads}
        check(f"distinct immediate PCI parents ({tag})",
              all(isinstance(p, str) and BRIDGE_RE.fullmatch(p)
                  for p in parents)
              and len(set(pkeys)) == len(pkeys)
              and not (set(pkeys) & inst_keys),
              (f"{parents}", "canonical PCI bridge IDs, pairwise distinct, "
                           "not an adapter's own instance path"))
        for a in ads:
            ident = a.get("hardware_identity")
            label = str(ident)[:64]
            parsed = parse_hw_identity(ident)
            fields = {k: hkey(a.get(k)) for k in PCI_ID_FIELDS}
            check(f"hardware_identity grammar + PCI ID fields ({tag}): "
                  f"{label!r}",
                  parsed is not None
                  and all(fields[k] == parsed[k] for k in fields),
                  f"fields {fields}" + ("" if parsed else
                                        " — identity fails canonical grammar"))
            inst = pci_of(a).get("instance_id")
            im = INSTANCE_RE.fullmatch(inst) if isinstance(inst, str) else None
            check(f"instance path grammar agrees with identity ({tag}): "
                  f"{label!r}",
                  im is not None and parsed is not None
                  and ["0x" + g for g in im.groups()]
                  == [parsed[k] for k in PCI_ID_FIELDS], inst)
            check(f"umd_version grammar ({tag}): {label!r}",
                  kind_ok(a.get("umd_version"), "ver"), a.get("umd_version"))
            check(f"display entries well-formed, no duplicates ({tag}): "
                  f"{label!r}", displays_well_formed(a.get("displays")),
                  a.get("displays"))
        for spec in rules["adapters"]:
            a = find_adapter(ads, spec["match"])
            if a is None:
                check(f"adapter present ({tag}): {spec['match']}", False,
                      "not found or ambiguous")
                continue
            check(f"adapter present ({tag}): {spec['match']}", True,
                  a.get("hardware_identity"))
            parsed = parse_hw_identity(a.get("hardware_identity"))
            vram = a.get("dedicated_vram_mb")
            lo, hi = spec["vram_band"]
            desc = a.get("description")
            check(f"model binding: description/vendor/device/subsystem/VRAM "
                  f"({tag}): {spec['match']}",
                  isinstance(desc, str)
                  and bool(re.fullmatch(spec["description_re"], desc))
                  and hkey(a.get("vendor_id")) == spec["vendor_id"]
                  and hkey(a.get("device_id")) in spec["device_ids"]
                  and (spec["subsys_vendor"] is None
                       or (parsed is not None
                           and parsed["subsys_vendor"] == spec["subsys_vendor"]))
                  and strict_int(vram) and lo <= vram <= hi,
                  (f"desc {desc!r} vendor {a.get('vendor_id')!r} device "
                   f"{a.get('device_id')!r} subsys-vendor "
                   f"{parsed['subsys_vendor'] if parsed else None!r} vram "
                   f"{vram!r} MB",
                   f"/{spec['description_re']}/, {spec['vendor_id']} "
                   f"{sorted(spec['device_ids'])}, subsys vendor "
                   f"{spec['subsys_vendor']}, VRAM {lo}-{hi} MB"))
            pci = pci_of(a)
            chain = chain_of(a)
            resolved = (pci.get("resolved") is True and chain is not None
                        and chain_shape_ok(chain)
                        and pci_hops(chain) == spec["pci_hops"]
                        and chain[0].casefold()
                        != str(pci.get("instance_id")).casefold())
            check(f"PCI resolved with bridge chain ({tag}): {spec['match']}",
                  resolved,
                  (f"resolved={pci.get('resolved')}, chain={chain!r}",
                   f"resolved PCI and a canonical chain (PnP IDs, PCI parent "
                   f"first, exactly {spec['pci_hops']} PCI hop(s) for "
                   f"{spec['attach']} attach)"))
            bdf_vals = {k: pci.get(k) for k in ("bus", "device", "function")}
            in_range = all(strict_int(v) and PCI_RANGES[k][0] <= v
                           <= PCI_RANGES[k][1] for k, v in bdf_vals.items())
            hops = pci_hops(chain) if chain is not None else -1
            check(f"identity slot suffix matches pci b.d.f, in range ({tag}): "
                  f"{spec['match']}",
                  parsed is not None and in_range
                  and all(parsed[k] == v for k, v in bdf_vals.items())
                  and (bdf_vals["bus"] == 0) == (hops == 0),
                  (f"identity {a.get('hardware_identity')!r} vs pci "
                   f"{bdf_vals}, {hops} PCI hop(s)",
                   "identity suffix equal to strict-integer pci fields within "
                   "bus 0-255 / device 0-31 / function 0-7, bus 0 only "
                   "without a PCI parent"))
            lv = {k: link_of(a).get(k) for k in LINK_FIELDS}
            if spec.get("expect_uma"):
                link_ok = (all(strict_int(v) for v in lv.values())
                           and (all(v == -1 for v in lv.values())
                                or link_plausible(lv)))
            else:
                link_ok = (link_plausible(lv)
                           and lv["max_speed_gen"] == spec["max_gen"]
                           and lv["max_width"] == spec["max_width"])
            check(f"link fields strict, in range, max = card capability "
                  f"({tag}): {spec['match']}", link_ok,
                  (f"{lv}", f"strict plausible values, max "
                            f"Gen{spec.get('max_gen')} x{spec.get('max_width')} "
                            f"(UMA: all -1 together)"))
            displays = a.get("displays")
            if spec.get("display_required"):
                check(f"primary owns {PRIMARY_DISPLAY['width']}x"
                      f"{PRIMARY_DISPLAY['height']}@"
                      f"{PRIMARY_DISPLAY['refresh_hz']:g}Hz path ({tag}): "
                      f"{spec['match']}",
                      displays_well_formed(displays)
                      and any(display_matches_primary(d) for d in displays),
                      displays)
            else:
                check(f"secondary is headless ({tag}): {spec['match']}",
                      displays == [], displays)
            uma = d12_of(a).get("uma")
            if spec.get("expect_uma"):
                check(f"UMA architecture ({tag}): {spec['match']}",
                      strict_int(uma) and uma == 1,
                      (f"uma={uma!r}", "integer 1"))
            else:
                check(f"discrete (non-UMA) architecture ({tag}): "
                      f"{spec['match']}",
                      strict_int(uma) and uma == 0,
                      (f"uma={uma!r}", "integer 0 (unresolved architecture "
                                       "is rejected)"))

    # --- same-boot consistency across captures (hardware AND software sets)
    tup_idle = sort_safe(identity_tuple(a) for a in hw_adapters(idle))
    tup_load = sort_safe(identity_tuple(a) for a in hw_adapters(load))
    check("idle/load identity tuples match (luid, hardware_identity, "
          "instance_id)", tup_idle == tup_load, f"{tup_idle} vs {tup_load}")
    full_idle = sort_safe(same_boot_tuple(a) for a in all_adapters(idle))
    full_load = sort_safe(same_boot_tuple(a) for a in all_adapters(load))
    check("idle/load same-boot tuples match (description, IDs, chain, VRAM, "
          "UMD, UMA, link caps, displays; all adapters)",
          full_idle == full_load,
          "differs" if full_idle != full_load else "identical")

    # --- load-only: negotiated link, idle-vs-load width, attach class
    adapters = hw_adapters(load)
    attach_map = sect(op, "reviewer_classification").get(
        "attach_by_identity")
    attach_map = attach_map if isinstance(attach_map, dict) else {}
    idset = {hkey(a.get("hardware_identity")) for a in adapters}
    check("attach classification keyed exactly by observed identities",
          set(attach_map) == idset,
          f"keys {sorted(map(str, attach_map))} vs {sorted(map(str, idset))}")
    for spec in rules["adapters"]:
        a = find_adapter(adapters, spec["match"])
        if a is None:
            continue
        pci = pci_of(a)
        chain = chain_of(a)
        resolved = (pci.get("resolved") is True and chain is not None
                    and chain_shape_ok(chain)
                    and pci_hops(chain) == spec["pci_hops"])
        if spec["load_gen"] is not None:
            gen, width = link_of(a).get("cur_speed_gen"), \
                link_of(a).get("cur_width")
            ok = (strict_int(gen) and gen == spec["load_gen"]
                  and strict_int(width) and width == spec["load_width"])
            check(f"negotiated under load: {spec['match']} "
                  f"Gen{spec['load_gen']} x{spec['load_width']}", ok,
                  (f"observed Gen{gen!r} x{width!r}",
                   f"Gen{spec['load_gen']} x{spec['load_width']} as strict "
                   f"integers"))
            ai = find_adapter(hw_adapters(idle), spec["match"])
            wi = link_of(ai).get("cur_width") if ai else None
            check(f"idle width <= load width: {spec['match']}",
                  strict_int(wi) and strict_int(width) and wi <= width,
                  f"idle x{wi!r} vs load x{width!r}")
        att = attach_map.get(a.get("hardware_identity")) \
            if isinstance(a.get("hardware_identity"), str) else None
        check(f"attach classification: {spec['match']} = {spec['attach']}",
              resolved and att == spec["attach"],
              (f"reviewer recorded {att!r}",
               f"{spec['attach']!r} with resolved PCI and a canonical chain "
               f"of {spec['pci_hops']} PCI hop(s)"))

    # --- attestations
    att = sect(op, "attestations")
    for key in rules["forbidden_attestations"]:
        check(f"attestation: {key}", att.get(key) is True, att.get(key))
    for key in rules["occupied_attestations"]:
        check(f"attestation (ruled occupied, must be false): {key}",
              att.get(key) is False, att.get(key))

    # --- full operator contract
    for path, kind in contract.items():
        na_allowed = kind.endswith("?")
        k = kind.rstrip("?")
        v, present = get_path(op, path)
        if not present or v is None:
            check(f"contract field: {path}", False,
                  ("absent", "a value, or a structured N/A where allowed"))
        elif is_na(v):
            check(f"contract field: {path}", na_allowed,
                  (f"structured N/A <{v['na']!r}>",
                   "a value: N/A is not allowed for this field on this bench"))
        else:
            ok = kind_ok(v, k, path)
            check(f"contract field: {path}", ok,
                  (f"value <{v!r}> ({k})", f"a valid {k}"))

    # --- artifact hashes are hashes OF DIFFERENT, NON-EMPTY ARTIFACTS
    hashes = [get_path(op, p)[0] for p in SHA_FIELDS] + \
        [load.get("probe_binary_sha256")]
    check("artifact hashes plausible and pairwise distinct",
          all(hash_plausible(h) for h in hashes)
          and len(set(hashes)) == len(hashes), [str(h)[:16] for h in hashes])

    # --- identity-keyed GPU serial accounting
    smap, _ = get_path(op, "identity.gpu_serials")
    others = {str(get_path(op, p)[0]).casefold() for p in OTHER_SERIAL_FIELDS}
    na_ok_ids = set()
    for spec in rules["adapters"]:
        if spec.get("expect_uma"):
            a = find_adapter(adapters, spec["match"])
            if a is not None:
                na_ok_ids.add(hkey(a.get("hardware_identity")))
    if not isinstance(smap, dict) or is_na(smap) \
            or any(not isinstance(v, dict) for v in smap.values()):
        check("gpu serial map shape", False,
              "identity-keyed mapping required: "
              "{identity: {'serial': ...} | {'na': reason}}")
    else:
        check("one serial entry per observed adapter", set(smap) == idset,
              f"keys {sorted(smap)} vs adapters {sorted(map(str, idset))}")
        serials = []
        for ident, entry in sorted(smap.items()):
            if is_na(entry):
                check(f"serial N/A only for integrated adapter: {ident}",
                      ident in na_ok_ids,
                      (f"N/A <{entry['na']!r}>",
                       "a recorded serial: the bench rules say this adapter "
                       "is discrete"))
            elif set(entry) == {"serial"} and serial_ok(entry["serial"],
                                                        others):
                serials.append(entry["serial"])
                check(f"serial recorded: {ident}", True, "present")
            else:
                check(f"serial recorded: {ident}", False,
                      (f"entry {entry!r}",
                       "{'serial': canonical string, not a plaintext N/A, not "
                       "another recorded serial} or a structured N/A"))
        folded = [s.casefold() for s in serials]
        check("physical serials unique (case-insensitive)",
              len(set(folded)) == len(folded), serials)

    # --- pinned OS
    osd = sect(op, "operating_system")
    check("pinned OS edition", osd.get("edition") == PINNED_OS["edition"],
          osd.get("edition"))
    check("pinned OS version", osd.get("version") == PINNED_OS["version"],
          osd.get("version"))
    check("pinned OS build", osd.get("build") == PINNED_OS["build"],
          osd.get("build"))
    ups = osd.get("installed_updates") or []
    check("pinned cumulative update present",
          isinstance(ups, list) and PINNED_OS["required_update"] in ups, ups)

    # --- sanity verdicts
    san = sect(op, "sanity")
    check("sanity workload passed",
          san.get("spinning_cube_copy_loop_result") == "pass",
          san.get("spinning_cube_copy_loop_result"))
    check("gpu clocks within historical band",
          san.get("gpu_clock_band") == "within historical band",
          san.get("gpu_clock_band"))
    check("no thermal throttling",
          san.get("thermal_throttle_observed") is False,
          san.get("thermal_throttle_observed"))
    check("no device removal / validation errors",
          san.get("device_removal_or_validation_error") is False,
          san.get("device_removal_or_validation_error"))

    return rows, all(r[1] == "PASS" for r in rows)


# ---------------------------------------------------------- drift (topology)

def _reject_dup_keys(pairs):
    # Strict object_pairs_hook: json.loads otherwise keeps the LAST duplicate
    # silently, so a file can carry two probe_version / bench values and
    # validate against whichever one the parser happens to keep.
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def _reject_constant(name):
    raise ValueError(f"non-standard JSON number {name}")


def _parse_float(text):
    v = float(text)
    if not math.isfinite(v):           # "1e400" overflows to inf silently
        raise ValueError(f"non-finite number {text}")
    return v


def strict_loads(text):
    """json.loads with duplicate keys, NaN/Infinity/-Infinity and
    overflow-to-infinity floats rejected at every nesting level."""
    return json.loads(text, object_pairs_hook=_reject_dup_keys,
                      parse_constant=_reject_constant,
                      parse_float=_parse_float)


def nonfinite_path(obj):
    """First path holding a non-finite float, or None (iterative walk). The
    JSON NaN singleton compares equal to itself by identity, so in-process
    callers need this even though the file loader already rejects NaN."""
    stack = [(obj, "$")]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, float) and not math.isfinite(cur):
            return path
        if isinstance(cur, dict):
            stack.extend((v, f"{path}.{k}") for k, v in cur.items())
        elif isinstance(cur, list):
            stack.extend((v, f"{path}[{i}]") for i, v in enumerate(cur))
    return None


def bad_string_path(obj):
    """First path holding a string with C0/C1 control characters or UTF-16
    surrogates, or None (iterative walk). The probe escapes controls and
    Windows never yields lone surrogates, so either is fabrication or
    corruption — and a lone surrogate cannot even be printed in a report."""
    stack = [(obj, "$")]
    while stack:
        cur, path = stack.pop()
        if isinstance(cur, str):
            if any(ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F
                   or 0xD800 <= ord(c) <= 0xDFFF for c in cur):
                return path
        elif isinstance(cur, dict):
            stack.extend((v, f"{path}.{k}") for k, v in cur.items())
            if any(isinstance(k, str) and any(
                    ord(c) < 0x20 or 0x7F <= ord(c) <= 0x9F
                    or 0xD800 <= ord(c) <= 0xDFFF for c in k) for k in cur):
                return path + ".<key>"
        elif isinstance(cur, list):
            stack.extend((v, f"{path}[{i}]") for i, v in enumerate(cur))
    return None


def safe_dumps(obj):
    try:
        return json.dumps(obj, sort_keys=True, default=repr, allow_nan=False)
    except ValueError:
        return "!non-finite"


def json_depth(obj):
    # Iterative (never recursive) nesting measurement.
    depth, stack = 0, [(obj, 1)]
    while stack:
        cur, d = stack.pop()
        depth = max(depth, d)
        if d > MAX_JSON_DEPTH:
            return d
        if isinstance(cur, dict):
            stack.extend((x, d + 1) for x in cur.values())
        elif isinstance(cur, list):
            stack.extend((x, d + 1) for x in cur)
    return depth


def load_json(path, max_depth=MAX_JSON_DEPTH):
    """(obj, error). Every malformed-input class maps to an error string so
    callers exit with the invalid-input code, never a traceback. Documents
    nested deeper than MAX_JSON_DEPTH are rejected at the boundary so no
    later repr()/dumps()/deepcopy can overflow the stack."""
    try:
        with open(path, encoding="utf-8") as f:
            obj = strict_loads(f.read())
    except (OSError, ValueError, RecursionError, UnicodeError) as e:
        return None, (f"{path}: unreadable or malformed JSON "
                      f"({type(e).__name__}: {str(e)[:80]})")
    if json_depth(obj) > max_depth:
        return None, f"{path}: JSON nested deeper than {max_depth} levels"
    bad = bad_string_path(obj)
    if bad is not None:
        return None, (f"{path}: control character or UTF-16 surrogate in a "
                      f"string at {bad}")
    return obj, None


def load_drift_identities(path):
    """Parse one probe JSON for drift comparison. Returns (tuples, error).
    Applies the acceptance path's structural rules so that a capture the
    validator would reject can never anchor a drift PASS."""
    probe, err = load_json(path)
    if err:
        return None, err
    if not isinstance(probe, dict) or probe.get("schema") != PROBE_SCHEMA:
        got = probe.get("schema") if isinstance(probe, dict) else type(probe)
        return None, f"{path}: schema {got!r}, expected {PROBE_SCHEMA!r}"
    raw = probe.get("adapters")
    if not isinstance(raw, list) or not all(isinstance(a, dict) for a in raw):
        return None, f"{path}: adapters is not a list of objects"
    if not all(isinstance(a.get("software_adapter", False), bool)
               for a in raw):
        return None, f"{path}: non-boolean software_adapter flag"
    for a in raw:
        if a.get("software_adapter") and not warp_like(a):
            return None, (f"{path}: software-flagged adapter "
                          f"{a.get('description')!r} is not WARP as the "
                          f"probe emits it")
    ads = hw_adapters(probe)
    if not ads:
        return None, f"{path}: no hardware adapters"
    luids = [hkey(a.get("luid")) for a in raw]
    if not all(isinstance(v, str) and LUID_RE.fullmatch(v)
               and v not in LUID_IMPOSSIBLE for v in luids) \
            or len(set(luids)) != len(luids):
        return None, f"{path}: non-canonical or duplicate luid"
    for a in ads:
        if not isinstance(a.get("pci"), dict):
            return None, f"{path}: adapter pci block is not an object"
        parsed = parse_hw_identity(a.get("hardware_identity"))
        if parsed is None or any(hkey(a.get(k)) != parsed[k]
                                 for k in PCI_ID_FIELDS):
            return None, (f"{path}: {a.get('hardware_identity')!r} fails the "
                          f"canonical identity grammar / PCI ID cross-check")
        inst = a["pci"].get("instance_id")
        im = INSTANCE_RE.fullmatch(inst) if isinstance(inst, str) else None
        if im is None or ["0x" + g for g in im.groups()] != \
                [parsed[k] for k in PCI_ID_FIELDS]:
            return None, f"{path}: instance path disagrees with identity"
        bdf = bdf_of(a)
        if (parsed["bus"], parsed["device"], parsed["function"]) != bdf \
                or not all(strict_int(v) for v in bdf) \
                or not all(PCI_RANGES[k][0] <= v <= PCI_RANGES[k][1]
                           for k, v in zip(("bus", "device", "function"),
                                           bdf)):
            return None, f"{path}: identity slot suffix vs pci b.d.f / range"
        if a["pci"].get("resolved") is not True:
            return None, f"{path}: PCI not resolved"
        chain = chain_of(a)
        if chain is None or not chain_shape_ok(chain) \
                or chain[0].casefold() == inst.casefold():
            return None, f"{path}: invalid bridge chain"
    bdfs = [bdf_of(a) for a in ads]
    buses = [b[0] for b in bdfs]
    if len(set(bdfs)) != len(bdfs) or (0, 0, 0) in bdfs \
            or len(set(buses)) != len(buses):
        return None, f"{path}: duplicate / host-bridge pci b.d.f {bdfs}"
    parents = [chain_of(a)[0].casefold() for a in ads]
    if len(set(parents)) != len(parents):
        return None, f"{path}: adapters share an immediate PCI parent"
    insts = [a["pci"]["instance_id"].casefold() for a in ads]
    if len(set(insts)) != len(insts) or set(insts) & set(parents):
        return None, f"{path}: duplicate instance paths or self-parenting"
    return sorted((a["hardware_identity"], a["pci"]["instance_id"],
                   tuple(chain_of(a))) for a in ads), None


def drift_topology(baseline, current):
    print("NOTE: TOPOLOGY-ONLY drift detection over hardware identity and "
          "PnP instance\npaths; it cannot detect replacement by an "
          "identical-model card. Serial\nverification lives in the observed "
          "manifest (operator-recorded serials).")
    a, ea = load_drift_identities(baseline)
    b, eb = load_drift_identities(current)
    if ea or eb:
        for e in (ea, eb):
            if e:
                print(f"  [ERROR] {e}")
        print("drift-topology: ERROR (fail-closed: invalid input is never "
              "a PASS)")
        return 2
    if a == b:
        print(f"drift-topology: PASS ({len(a)} identity tuples match)")
        return 0
    print("drift-topology: FAIL — topology identity drift")
    for t in a:
        print(f"  baseline: {t}")
    for t in b:
        print(f"  current:  {t}")
    return 1


# ----------------------------------------------------------- hash convention

def canonical_payload_sha256(observed):
    tmp = copy.deepcopy(observed)
    tmp.setdefault("hashes", {})["canonical_payload_sha256"] = None
    blob = json.dumps(tmp, indent=1, sort_keys=True,
                      allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(path):
    obs, err = load_json(path)
    if err or not isinstance(obs, dict):
        print(f"observed manifest: {err or 'not an object'}")
        return 2
    hashes = obs.get("hashes")
    if not isinstance(hashes, dict):
        print("observed manifest: 'hashes' is not an object")
        return 2
    ok1 = hashes.get("canonical_payload_sha256") == canonical_payload_sha256(obs)
    print(f"canonical_payload_sha256: {'PASS' if ok1 else 'FAIL'}")
    try:
        with open(path + ".sha256", encoding="utf-8") as f:
            detached = f.read().split()[0].strip()
        ok2 = detached == sha256_file(path)
        print(f"detached final-bytes hash: {'PASS' if ok2 else 'FAIL'}")
    except (OSError, IndexError, UnicodeError) as e:
        print(f"detached final-bytes hash: MISSING/UNREADABLE "
              f"({type(e).__name__})")
        ok2 = False
    return 0 if (ok1 and ok2) else 1


def main():
    # Report rows echo operator text; the bench's redirected stdout may not
    # be UTF-8 (Windows cp1252). Never let printing turn into a traceback.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", choices=list(RULES))
    ap.add_argument("--probe-idle")
    ap.add_argument("--probe-load")
    ap.add_argument("--operator")
    ap.add_argument("--expected-probe-sha256",
                    help="SHA-256 of the probe binary from the bench's "
                         "Get-FileHash cross-check (required for --bench; "
                         "hex case is normalized)")
    ap.add_argument("--out")
    ap.add_argument("--emit-operator-template", choices=list(RULES))
    ap.add_argument("--check", help="verify an observed manifest's hashes")
    ap.add_argument("--drift-topology", nargs=2,
                    metavar=("BASELINE", "CURRENT"),
                    help="parse two probe JSONs and compare stable identity "
                         "tuples (topology-only)")
    args = ap.parse_args()

    if args.drift_topology:
        return drift_topology(*args.drift_topology)
    if args.check:
        return check_manifest(args.check)
    if args.emit_operator_template:
        t = copy.deepcopy(OPERATOR_TEMPLATE)
        t["bench"] = args.emit_operator_template
        json.dump(t, sys.stdout, indent=1, allow_nan=False)
        print()
        return 0
    if not (args.bench and args.probe_idle and args.probe_load
            and args.operator and args.expected_probe_sha256):
        ap.error("--bench, --probe-idle, --probe-load, --operator and "
                 "--expected-probe-sha256 are required")

    docs = {}
    for name, path in (("idle", args.probe_idle), ("load", args.probe_load),
                       ("operator", args.operator)):
        # Inputs get one level of headroom: the observed manifest wraps them
        # (probe_idle / probe_load) and must itself stay --check-able.
        obj, err = load_json(path, MAX_JSON_DEPTH - 1)
        if err or not isinstance(obj, dict):
            print(f"error: {name}: {err or 'top-level JSON is not an object'}")
            return 2
        docs[name] = obj
    rows, ok = validate(args.bench, docs["idle"], docs["load"],
                        docs["operator"],
                        args.expected_probe_sha256.strip().lower())

    print(f"== {args.bench} observed-manifest validation "
          f"(build manifest {MANIFEST_ID}) ==")
    fails = [r for r in rows if r[1] == "FAIL"]
    for name, verdict, detail in (fails if fails else rows):
        print(f"  [{verdict}] {name}: {detail}")
    print(f"  {len(rows)} checks; {len(fails)} failed")
    print(f"  mechanical validation: {'PASS' if ok else 'FAIL'}")
    print("  NOTE: independent conformance review is a separate, human step; "
          "this PASS does not by itself grant TOPOLOGY_ACCEPTED_G1_READY.")

    if args.out:
        observed = dict(
            schema="constellation-observed-manifest/3",
            build_manifest=MANIFEST_ID, bench=args.bench,
            mechanical_validation="PASS" if ok else "FAIL",
            expected_probe_sha256=args.expected_probe_sha256.strip().lower(),
            report=[dict(rule=n, verdict=v, detail=d) for n, v, d in rows],
            operator=docs["operator"],
            hashes=dict(
                probe_idle_sha256=sha256_file(args.probe_idle),
                probe_load_sha256=sha256_file(args.probe_load),
                canonical_payload_sha256=None,
            ),
            probe_idle=docs["idle"], probe_load=docs["load"],
        )
        if json_depth(observed) > MAX_JSON_DEPTH:
            print("error: assembled manifest exceeds the nesting budget")
            return 2
        observed["hashes"]["canonical_payload_sha256"] = \
            canonical_payload_sha256(observed)
        try:
            with open(args.out, "w") as f:
                json.dump(observed, f, indent=1, sort_keys=True,
                          allow_nan=False)
            with open(args.out + ".sha256", "w") as f:
                f.write(sha256_file(args.out) + "  " + args.out + "\n")
        except (OSError, RecursionError, TypeError, ValueError) as e:
            print(f"error: could not write {args.out}: {type(e).__name__}")
            return 2
        print(f"  wrote {args.out} + detached .sha256")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
