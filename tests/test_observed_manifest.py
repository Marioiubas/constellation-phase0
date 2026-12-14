#!/usr/bin/env python3
"""Tests for the observed-manifest validator v3.
Negative regressions for EVERY fail-open case in the board reviews (v1 + v2).
Run: python3 tests/test_observed_manifest.py"""

import sys
import re
import pathlib
import json
import tempfile
import subprocess

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
import observed_manifest as om  # noqa: E402

import hashlib
SHA = "ab" * 32
PROBE_SHA = hashlib.sha256(b"probe").hexdigest()


def sha_for(name):
    return hashlib.sha256(name.encode()).hexdigest()
TOOL = pathlib.Path(__file__).resolve().parent.parent / "tools" \
    / "observed_manifest.py"
DISPLAY_4K144 = {"width": 3840, "height": 2160, "refresh_hz": 143.996}


# Independent (test-local) reading of the probe's identity grammar so the
# fixtures never borrow the validator's own parser.
_ID = re.compile(r"VEN_(\w{4})&DEV_(\w{4})&SUBSYS_(\w{8})&REV_(\w{2})"
                 r"@(\d+)\.(\d+)\.(\d+)")


def adapter(desc, ident, luid, inst, gen, width, displays,
            resolved=True, chain=3, uma=0, max_gen=None, max_width=None,
            port="08", vram=16303, umd="32.0.15.8112"):
    ven, dev_id, sub, rev, bus, dev, fn = _ID.fullmatch(ident).groups()
    # Real PnP shapes: the instance path repeats the PCI IDs; the parent
    # chain runs root-port -> ACPI PCI bus -> HAL -> PnP root.
    inst = f"PCI\\VEN_{ven}&DEV_{dev_id}&SUBSYS_{sub}&REV_{rev}\\{inst}"
    full_chain = [f"PCI\\VEN_1022&DEV_14DA&SUBSYS_14DA1022&REV_00"
                  f"\\3&11583659&0&{port}",
                  "ACPI\\PNP0A08\\0", "ACPI_HAL\\PNP0C08\\0",
                  "HTREE\\ROOT\\0"][:max(chain, 1)]
    return {
        "description": desc, "hardware_identity": ident, "luid": luid,
        "vendor_id": "0x" + ven, "device_id": "0x" + dev_id,
        "subsys_id": "0x" + sub, "revision": "0x" + rev,
        "software_adapter": False,
        "dedicated_vram_mb": vram, "umd_version": umd,
        "d3d12": {"uma": uma},
        "pci": {"resolved": resolved, "instance_id": inst,
                "bus": int(bus), "device": int(dev), "function": int(fn),
                "link": {"cur_speed_gen": gen, "cur_width": width,
                         "max_speed_gen": gen if max_gen is None else max_gen,
                         "max_width": width if max_width is None
                         else max_width},
                "parent_bridge_chain": full_chain if chain else []},
        "displays": [dict(DISPLAY_4K144)] * displays,
    }


LAB_A_IDS = ["VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@1.0.0",
             "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@2.0.0"]
LAB_B_IDS = ["VEN_1002&DEV_7480&SUBSYS_E4521DA2&REV_C1@1.0.0",
             "VEN_1002&DEV_15BF&SUBSYS_88771043&REV_C1@5.0.0"]


def probe(bench, condition, when="2026-08-22T10:00:00Z", session="S1",
          host="BENCH01", binary=PROBE_SHA,
          version=om.EXPECTED_PROBE_VERSION, os_build="26200.9168"):
    if bench == "LAB-A":
        ads = [adapter("NVIDIA GeForce RTX 5070", LAB_A_IDS[0],
                       "0x0000000000012345", "4&1A2B3C4D&0&0008",
                       5, 8, 1, max_gen=5, max_width=16, port="08",
                       vram=12227),
               adapter("NVIDIA GeForce RTX 4060 Ti", LAB_A_IDS[1],
                       "0x0000000000012346", "4&2B3C4D5E&0&0009",
                       4, 8, 0, port="09", vram=16303)]
    else:
        ads = [adapter("AMD Radeon RX 7600 XT", LAB_B_IDS[0],
                       "0x0000000000023456", "4&3C4D5E6F&0&0008",
                       4, 8, 1, port="08", vram=16303, umd="32.0.21034.5"),
               adapter("AMD Radeon(TM) 780M Graphics", LAB_B_IDS[1],
                       "0x0000000000023457", "4&4D5E6F70&0&0041",
                       -1, -1, 0, uma=1, port="41", vram=512,
                       umd="32.0.21034.5")]
    return {"schema": "constellation-topology-probe/1",
            "probe_version": version,
            "session": {"session_id": session, "condition": condition,
                        "captured_utc": when, "host_name": host},
            "probe_binary_sha256": binary,
            "host": {"os_build": os_build, "os_version": "10.0",
                     "processors": 16, "memory_mb": 65231},
            "adapters": ads}


def operator(bench):
    if bench == "LAB-A":
        attach = {LAB_A_IDS[0]: "cpu", LAB_A_IDS[1]: "cpu"}
        serials = {LAB_A_IDS[0]: {"serial": "SER-5070-1"},
                   LAB_A_IDS[1]: {"serial": "SER-4060TI-1"}}
        amd = {"na": "no AMD hardware on LAB-A"}
        nv = "581.12"
    else:
        attach = {LAB_B_IDS[0]: "cpu", LAB_B_IDS[1]: "package"}
        serials = {LAB_B_IDS[0]: {"serial": "SER-7600XT-1"},
                   LAB_B_IDS[1]: {"na": "integrated into CPU package; "
                                        "CPU batch recorded"}}
        amd = "26.6.4"
        nv = {"na": "no NVIDIA hardware on LAB-B"}
    return {
        "bench": bench,
        "identity": {"bench_asset_tag": "T1", "assembler": "operator-1",
                     "assembly_completed_utc": "2026-08-22T09:00:00Z",
                     "chassis_serial": "CH1", "motherboard_serial": "MB1",
                     "cpu_serial_or_batch": "CPU-BATCH-1",
                     "gpu_serials": serials, "psu_serial": "PSU1"},
        "firmware": {"bios_version": "1203",
                     "bios_image_sha256": sha_for("bios"),
                     "settings_export_or_photos_sha256": sha_for("settings")},
        "operating_system": {"edition": "Windows 11 Pro", "version": "25H2",
                             "build": "26200.9168",
                             "installed_updates": ["KB5121003"],
                             "system_image_sha256": sha_for("image")},
        "reviewer_classification": {"attach_by_identity": attach,
                                    "board_block_diagram_sha256":
                                        sha_for("diagram"),
                                    "physical_population_photo_sha256":
                                        sha_for("photo")},
        "attestations": {"m2_2_empty": True,
                         "pciex16_g5_2_empty": bench != "LAB-A",
                         "pciex16_g4_3_empty": True, "no_risers": True},
        "system_state": {"resizable_bar_state": "enabled",
                         "hags_state": "on", "vbs_hvci_state": "enabled",
                         "vrr_state": "disabled"},
        "software_fingerprint": {"nvidia_driver": nv, "amd_driver": amd,
                                 "directx_agility_sdk": "1.716",
                                 "dxc": "1.8.2506", "pix": "2508.09",
                                 "presentmon": "2.3.1",
                                 "gpuview_wpr": "11.0.26100",
                                 "hwinfo64": "8.30"},
        "sanity": {"spinning_cube_copy_loop_result": "pass",
                   "gpu_clock_band": "within historical band",
                   "thermal_throttle_observed": False,
                   "device_removal_or_validation_error": False},
    }


def run(bench="LAB-A", idle=None, load=None, op=None):
    idle = idle or probe(bench, "idle")
    load = load or probe(bench, "load", when="2026-08-22T10:30:00Z")
    op = op or operator(bench)
    return om.validate(bench, idle, load, op, PROBE_SHA)


def failed(rows, needle):
    return any(needle in r[0] and r[1] == "FAIL" for r in rows)


def pair(bench="LAB-A"):
    return (probe(bench, "idle"),
            probe(bench, "load", when="2026-08-22T10:30:00Z"))


def test_lab_a_passes():
    rows, ok = run("LAB-A")
    assert ok, [r for r in rows if r[1] != "PASS"]


def test_lab_b_passes():
    # also covers: structured N/A accepted where the bench allows it
    # (NVIDIA driver, 780M serial) and refresh tolerance (143.996 Hz fixture)
    rows, ok = run("LAB-B")
    assert ok, [r for r in rows if r[1] != "PASS"]


# ---- v1 finding 2: the demonstrated fail-open cases

def test_bench_mismatch_fails():
    rows, ok = run("LAB-A", op=operator("LAB-B"))
    assert not ok and failed(rows, "operator bench matches")


def test_unresolved_pci_fails():
    idle, load = pair()
    for p in (idle, load):
        for a in p["adapters"]:
            a["pci"]["resolved"] = False
            a["pci"]["parent_bridge_chain"] = []
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "PCI resolved")
    assert failed(rows, "attach classification")


def test_missing_sections_fail():
    op = operator("LAB-A")
    for section in ("operating_system", "system_state", "software_fingerprint"):
        bad = {k: v for k, v in op.items() if k != section}
        rows, ok = run("LAB-A", op=bad)
        assert not ok and failed(rows, f"contract field: {section}."), section


def test_bad_sha_fails():
    op = operator("LAB-A")
    op["firmware"]["bios_image_sha256"] = "not-a-sha"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "firmware.bios_image_sha256")


# ---- transition contract

def test_wrong_os_pin_fails():
    op = operator("LAB-A")
    op["operating_system"]["build"] = "26100.1000"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "pinned OS build")


def test_missing_kb_fails():
    op = operator("LAB-A")
    op["operating_system"]["installed_updates"] = []
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "cumulative update")


def test_na_not_allowed_where_contract_requires_value():
    op = operator("LAB-A")
    op["firmware"]["bios_version"] = {"na": "did not record"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "firmware.bios_version")


# ---- v2 ruling: bench-specific driver N/A policy

def test_lab_a_nvidia_driver_na_fails():
    op = operator("LAB-A")
    op["software_fingerprint"]["nvidia_driver"] = {"na": "skipped"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "software_fingerprint.nvidia_driver")


def test_lab_b_amd_driver_na_fails():
    op = operator("LAB-B")
    op["software_fingerprint"]["amd_driver"] = {"na": "skipped"}
    rows, ok = run("LAB-B", op=op)
    assert not ok and failed(rows, "software_fingerprint.amd_driver")


# ---- v2 ruling: identity uniqueness + complete-tuple stability

def test_duplicate_luid_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["luid"] = p["adapters"][0]["luid"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical luid")


def test_duplicate_hardware_identity_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["hardware_identity"] = \
            p["adapters"][0]["hardware_identity"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical hardware_identity")


def test_duplicate_instance_id_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["pci"]["instance_id"] = \
            p["adapters"][0]["pci"]["instance_id"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical pci.instance_id")


def test_instance_path_change_between_captures_fails():
    idle, load = pair()
    load["adapters"][0]["pci"]["instance_id"] = "PCI\\VEN_10DE&DEV_2F04\\MOVED"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "identity tuples match")


def test_luid_change_between_captures_fails():
    # LUIDs are per-boot: a change means the captures span a reboot.
    idle, load = pair()
    load["adapters"][0]["luid"] = "0x00000000DEADBEEF"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "identity tuples match")


# ---- adversarial finding: whitespace/unicode identity perturbation
# A demonstrated bypass: one physical card cloned into a "second adapter"
# whose luid/hardware_identity/instance_id differ only by a trailing space
# (or an invisible zero-width space) passed the full validation with a
# signed manifest. Identity strings must be canonical (printable ASCII, no
# whitespace) before uniqueness counts.

def _cloned_pair(perturb):
    idle, load = pair()
    for p in (idle, load):
        real = p["adapters"][0]
        clone = json.loads(json.dumps(real))
        clone["description"] = "NVIDIA GeForce RTX 4060 Ti"
        clone["displays"] = []
        clone["pci"]["link"] = {"cur_speed_gen": 4, "cur_width": 8}
        for field in ("luid", "hardware_identity"):
            clone[field] = real[field] + perturb
        clone["pci"]["instance_id"] = real["pci"]["instance_id"] + perturb
        p["adapters"] = [real, clone]
    op = operator("LAB-A")
    spaced = LAB_A_IDS[0] + perturb
    op["identity"]["gpu_serials"] = {
        LAB_A_IDS[0]: {"serial": "SER-5070-1"},
        spaced: {"serial": "SER-4060TI-1"}}
    op["reviewer_classification"]["attach_by_identity"] = {
        LAB_A_IDS[0]: "cpu", spaced: "cpu"}
    return idle, load, op


def test_trailing_space_clone_fails():
    idle, load, op = _cloned_pair(" ")
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "unique canonical")


def test_zero_width_space_clone_fails():
    idle, load, op = _cloned_pair("​")
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "unique canonical")


def test_identity_slot_suffix_must_match_pci_bdf():
    # Same slot listed twice under a cosmetically different "@b.d.f" suffix.
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["hardware_identity"] = "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.1"
    op = operator("LAB-A")
    op["identity"]["gpu_serials"] = {
        LAB_A_IDS[0]: {"serial": "SER-5070-1"},
        "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.1": {"serial": "SER-4060TI-1"}}
    op["reviewer_classification"]["attach_by_identity"] = {
        LAB_A_IDS[0]: "cpu", "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.1": "cpu"}
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "identity slot suffix matches pci b.d.f")


# ---- v2 ruling: display hard rule (4K 144 Hz on designated primary)

def test_wrong_resolution_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["displays"] = [
            {"width": 2560, "height": 1440, "refresh_hz": 144.0}]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "primary owns")


def test_wrong_refresh_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["displays"] = [
            {"width": 3840, "height": 2160, "refresh_hz": 60.0}]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "primary owns")


# ---- v2 ruling: operator/capture consistency

def test_assembly_after_capture_fails():
    op = operator("LAB-A")
    op["identity"]["assembly_completed_utc"] = "2026-08-22T11:00:00Z"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "assembly precedes captures")


def test_probe_version_mismatch_fails():
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z",
                 version="constellation-probe/1.0.0")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "expected probe version")
    assert failed(rows, "identical probe version")


def test_wrong_probe_os_build_fails():
    idle = probe("LAB-A", "idle", os_build="26100.100")
    rows, ok = run("LAB-A", idle=idle)
    assert not ok and failed(rows, "probe host os_build")


def test_idle_only_unresolved_pci_fails():
    idle, load = pair()
    for a in idle["adapters"]:
        a["pci"]["resolved"] = False
        a["pci"]["parent_bridge_chain"] = []
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "PCI resolved with bridge chain (idle)")


def test_system_state_enum_enforced():
    for field, bad in (("resizable_bar_state", "banana"),
                       ("hags_state", "unknown"),
                       ("vbs_hvci_state", "probably"),
                       ("vrr_state", "yes")):
        op = operator("LAB-A")
        op["system_state"][field] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, f"system_state.{field}"), field
    op = operator("LAB-A")
    del op["system_state"]["vrr_state"]
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "system_state.vrr_state")


# ---- v2 ruling: identity-keyed GPU serial accounting

def test_old_style_serial_list_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"] = ["G1", "G2"]
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "gpu serial map shape")


def test_missing_serial_entry_fails():
    op = operator("LAB-A")
    del op["identity"]["gpu_serials"][LAB_A_IDS[1]]
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "one serial entry per observed adapter")


def test_serial_na_on_discrete_gpu_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"na": "could not find it"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "serial N/A only for integrated")


def test_duplicate_physical_serials_fail():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"serial": "SER-5070-1"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "physical serials unique")


# ---- adversarial round 2: driver content, forged UMA, serial canonicality,
#      hidden adapters, strict display types

def test_zwsp_driver_on_required_vendor_fails():
    for bench, field in (("LAB-A", "nvidia_driver"), ("LAB-B", "amd_driver")):
        op = operator(bench)
        op["software_fingerprint"][field] = "​"
        rows, ok = run(bench, op=op)
        assert not ok and failed(rows, f"software_fingerprint.{field}"), bench


def test_plaintext_na_driver_fails():
    for value in ("N/A", "n/a", "unknown"):
        op = operator("LAB-A")
        op["software_fingerprint"]["nvidia_driver"] = value
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(
            rows, "software_fingerprint.nvidia_driver"), value


def test_string_refresh_fails():
    for bad in ("144.0", " 1_44.0 ", "1.44e2"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["displays"] = [
                {"width": 3840, "height": 2160, "refresh_hz": bad}]
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "primary owns"), bad


def test_forged_uma_does_not_unlock_serial_na():
    # A load capture recasting the discrete 7600 XT as UMA must neither pass
    # the architecture check nor unlock a serial N/A for it.
    idle, load = pair("LAB-B")
    load["adapters"][0]["d3d12"]["uma"] = 1
    op = operator("LAB-B")
    op["identity"]["gpu_serials"][LAB_B_IDS[0]] = {
        "na": "serial sticker unreadable"}
    rows, ok = run("LAB-B", idle=idle, load=load, op=op)
    assert not ok
    assert failed(rows, "discrete (non-UMA) architecture (load)")
    assert failed(rows, "serial N/A only for integrated")


def test_zwsp_serial_duplicate_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {
        "serial": "SER-5070-1​"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "serial recorded")


def test_zwsp_empty_serial_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"serial": "​"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "serial recorded")


def test_malformed_serial_entry_fails():
    for entry in ({"serial": ""}, {"serial": "X1", "extra": 1}):
        op = operator("LAB-A")
        op["identity"]["gpu_serials"][LAB_A_IDS[1]] = entry
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, "serial recorded"), entry


def test_hidden_gpu_behind_software_flag_fails():
    idle, load = pair()
    for p in (idle, load):
        ghost = adapter("NVIDIA GeForce RTX 4090", "VEN_10DE&DEV_2684&SUBSYS_00000000&REV_A1@3.0.0",
                        "0x0000000000034567", "PCI\\VEN_10DE&DEV_2684\\E5",
                        4, 16, 0)
        ghost["software_adapter"] = True
        p["adapters"].append(ghost)
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "software adapters are WARP-only")


def test_non_bool_software_adapter_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["software_adapter"] = "false"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "software_adapter flags are booleans")


def test_refresh_tolerance_boundary():
    # tol = 1.0 Hz: 143.0 is inside, 142.9 is out.
    for hz, expect_ok in ((143.0, True), (142.9, False)):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["displays"] = [
                {"width": 3840, "height": 2160, "refresh_hz": hz}]
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert ok is expect_ok, (hz, [r for r in rows if r[1] != "PASS"])


def test_display_on_wrong_adapter_fails():
    # The 4K144 path hanging off the SECONDARY does not satisfy the primary.
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["displays"] = []
        p["adapters"][1]["displays"] = [dict(DISPLAY_4K144)]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "primary owns")


# ---- adversarial round 3 (board findings): trailing-newline regex bypass,
#      string bridge chains, discarded adapter entries, numeric coercion,
#      drift software-flag hiding, hostname fallback

def test_newline_tainted_identity_fields_fail():
    # re.match() + "$" let "$" match before a final newline; every identity
    # field must reject a trailing "\n" via fullmatch.
    for field in ("luid", "hardware_identity"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0][field] = p["adapters"][0][field] + "\n"
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, f"unique canonical {field}"), field
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["pci"]["instance_id"] += "\n"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical pci.instance_id")


def test_newline_tainted_sha_fails():
    op = operator("LAB-A")
    op["firmware"]["bios_image_sha256"] = SHA + "\n"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "firmware.bios_image_sha256")


def test_newline_tainted_probe_binary_hash_fails():
    idle, load = pair()
    for p in (idle, load):
        p["probe_binary_sha256"] = PROBE_SHA + "\n"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "probe binary hash present")


def test_newline_tainted_required_driver_fails():
    op = operator("LAB-A")
    op["software_fingerprint"]["nvidia_driver"] = "581.12\n"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "software_fingerprint.nvidia_driver")


def test_newline_tainted_serial_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"serial": "SER-4060TI-1\n"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "serial recorded")


def test_drift_rejects_newline_tainted_identity():
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["hardware_identity"] += "\n"
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 2


def test_string_bridge_chain_fails():
    for bad in ("trust-me-this-is-a-chain", ["PCI\\OK", ""],
                ["PCI\\OK", None], [{"bridge": 1}]):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["parent_bridge_chain"] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "PCI resolved with bridge chain"), bad


def test_non_dict_adapter_entry_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"].append("third adapter or corrupt evidence")
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "adapters is a list of objects")


def test_string_bdf_coercion_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["pci"]["bus"] = "1"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "identity slot suffix matches pci b.d.f")


def test_float_link_coercion_fails():
    idle, load = pair()
    load["adapters"][0]["pci"]["link"] = {"cur_speed_gen": 5.0,
                                          "cur_width": 8.0}
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "negotiated under load")


def test_bool_uma_coercion_fails():
    # False == 0 and True == 1 in Python; booleans are not evidence integers.
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["d3d12"]["uma"] = False
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "discrete (non-UMA) architecture")
    idle, load = pair("LAB-B")
    for p in (idle, load):
        p["adapters"][1]["d3d12"]["uma"] = True
    rows, ok = run("LAB-B", idle=idle, load=load)
    assert not ok and failed(rows, "UMA architecture")


def test_drift_rejects_gpu_hidden_behind_software_flag():
    cur = probe("LAB-A", "idle")
    ghost = adapter("NVIDIA GeForce RTX 4090", "VEN_10DE&DEV_2684&SUBSYS_00000000&REV_A1@3.0.0",
                    "0x0000000000034567", "PCI\\VEN_10DE&DEV_2684\\E5",
                    4, 16, 1)
    ghost["software_adapter"] = True
    cur["adapters"].append(ghost)
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 2


def test_unknown_host_name_fails():
    idle, load = pair()
    for p in (idle, load):
        p["session"]["host_name"] = "unknown"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "session block present")


def test_integer_probe_binary_hash_fails():
    # A 64-decimal-digit JSON integer stringifies entirely inside
    # [0-9a-f]{64}; the hash must BE a string (demonstrated bypass).
    idle, load = pair()
    for p in (idle, load):
        p["probe_binary_sha256"] = int("1" * 64)
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "probe binary hash present")


def test_operator_sections_as_strings_fail_without_crash():
    for section in ("attestations", "operating_system",
                    "reviewer_classification", "sanity"):
        op = operator("LAB-A")
        op[section] = "see attached photo"
        rows, ok = run("LAB-A", op=op)
        assert not ok, section


def test_non_str_identity_and_description_fail_without_crash():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["hardware_identity"] = 12345
        p["adapters"][1]["description"] = 67890
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok
    assert failed(rows, "unique canonical hardware_identity")
    assert failed(rows, "adapter present")


# ---- adversarial round 4 (board findings): PCI ID fields, idle link
#      block, PCI address ranges, case-variant serials

def test_missing_pci_id_fields_fail():
    for field in ("vendor_id", "device_id", "subsys_id", "revision"):
        idle, load = pair()
        for p in (idle, load):
            del p["adapters"][0][field]
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "hardware_identity grammar"), field


def test_pci_id_field_contradicts_identity_fails():
    for field, bad in (("device_id", "0x2803"), ("vendor_id", "0x1002"),
                       ("subsys_id", "0x00000000"), ("revision", "0xA2"),
                       ("device_id", "0x2f04")):   # lowercase is non-canonical
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0][field] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "hardware_identity grammar"), (field, bad)


def test_abbreviated_identity_fails_grammar():
    # An identity without SUBSYS/REV cannot be cross-checked, so it is not
    # canonical evidence even if it is unique and matches its slot.
    idle, load = pair()
    short = "VEN_10DE&DEV_2F04@1.0.0"
    for p in (idle, load):
        p["adapters"][0]["hardware_identity"] = short
    op = operator("LAB-A")
    op["identity"]["gpu_serials"] = {short: {"serial": "SER-5070-1"},
                                     LAB_A_IDS[1]: {"serial": "SER-4060TI-1"}}
    op["reviewer_classification"]["attach_by_identity"] = {
        short: "cpu", LAB_A_IDS[1]: "cpu"}
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "hardware_identity grammar")


def test_missing_idle_link_block_fails():
    idle, load = pair()
    del idle["adapters"][0]["pci"]["link"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "link fields strict, in range, max = card "
                                   "capability (idle)")


def test_link_out_of_range_fails():
    for lv in ({"cur_speed_gen": 7, "cur_width": 8, "max_speed_gen": 7,
                "max_width": 16},
               {"cur_speed_gen": 5, "cur_width": 3, "max_speed_gen": 5,
                "max_width": 16},
               {"cur_speed_gen": 5, "cur_width": 16, "max_speed_gen": 5,
                "max_width": 8},          # current exceeds max
               {"cur_speed_gen": 5, "cur_width": 8, "max_speed_gen": 5,
                "max_width": 8}):         # max contradicts card capability
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["link"] = dict(lv)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "link fields strict"), lv


def test_uma_link_policy():
    # 780M: all four -1 is the accepted "unavailable" form (positive
    # fixture); a mixed block or a missing field is not.
    for lv in ({"cur_speed_gen": 4, "cur_width": -1, "max_speed_gen": -1,
                "max_width": -1},
               {"cur_speed_gen": -1, "cur_width": -1, "max_speed_gen": -1}):
        idle, load = pair("LAB-B")
        for p in (idle, load):
            p["adapters"][1]["pci"]["link"] = dict(lv)
        rows, ok = run("LAB-B", idle=idle, load=load)
        assert not ok and failed(rows, "link fields strict"), lv
    idle, load = pair("LAB-B")
    for p in (idle, load):     # a real, plausible iGPU link is also fine
        p["adapters"][1]["pci"]["link"] = {
            "cur_speed_gen": 4, "cur_width": 16, "max_speed_gen": 4,
            "max_width": 16}
    rows, ok = run("LAB-B", idle=idle, load=load)
    assert ok, [r for r in rows if r[1] != "PASS"]


def test_pci_address_out_of_range_fails():
    # bus 999.99.9 with the identity suffix edited to agree is physically
    # impossible topology evidence.
    bad_id = "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@999.99.9"
    idle, load = pair()
    for p in (idle, load):
        a = p["adapters"][0]
        a["hardware_identity"] = bad_id
        a["pci"].update(bus=999, device=99, function=9)
    op = operator("LAB-A")
    op["identity"]["gpu_serials"] = {bad_id: {"serial": "SER-5070-1"},
                                     LAB_A_IDS[1]: {"serial": "SER-4060TI-1"}}
    op["reviewer_classification"]["attach_by_identity"] = {
        bad_id: "cpu", LAB_A_IDS[1]: "cpu"}
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok
    assert failed(rows, "identity slot suffix matches pci b.d.f, in range")
    for bus, dev, fn in ((256, 0, 0), (1, 32, 0), (1, 0, 8)):
        idle, load = pair()
        ident = f"VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@{bus}.{dev}.{fn}"
        for p in (idle, load):
            a = p["adapters"][0]
            a["hardware_identity"] = ident
            a["pci"].update(bus=bus, device=dev, function=fn)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "in range"), (bus, dev, fn)


def test_case_variant_duplicate_serial_fails():
    op = operator("LAB-A")
    op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"serial": "ser-5070-1"}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "physical serials unique")


# ---- adversarial round 5 (own refuters): leading-zero slot suffix, shared
#      b.d.f, host-bridge address, chain binding, model binding, WARP with
#      real IDs, same-boot consistency, pinned probe hash, grammar of luid /
#      instance path, placeholder hashes, occupied-slot attestation, attach
#      key symmetry, clock-band verdict, idle width, timestamps, crashes

def _rekey(op, old, new):
    for section, key in (("identity", "gpu_serials"),
                         ("reviewer_classification", "attach_by_identity")):
        m = op[section][key]
        m[new] = m.pop(old)


def test_leading_zero_slot_suffix_fails():
    for suffix in ("@01.0.0", "@001.0.0", "@1.00.0"):
        idle, load = pair()
        new = "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1" + suffix
        for p in (idle, load):
            p["adapters"][0]["hardware_identity"] = new
        op = operator("LAB-A")
        _rekey(op, LAB_A_IDS[0], new)
        rows, ok = run("LAB-A", idle=idle, load=load, op=op)
        assert not ok and failed(rows, "hardware_identity grammar"), suffix


def test_same_bdf_two_adapters_fails():
    idle, load = pair()
    new = "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.0"
    for p in (idle, load):
        a = p["adapters"][1]
        a["hardware_identity"] = new
        a["pci"].update(bus=1, device=0, function=0)
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[1], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "distinct pci b.d.f")


def test_host_bridge_address_fails():
    idle, load = pair()
    new = "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@0.0.0"
    for p in (idle, load):
        a = p["adapters"][1]
        a["hardware_identity"] = new
        a["pci"].update(bus=0, device=0, function=0)
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[1], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "never 0.0.0")


def test_clone_via_slot_suffix_fails():
    # Round-2 clone attack re-routed through the slot suffix instead of
    # whitespace: same silicon, same slot, distinct luid/instance path.
    idle, load = pair()
    new = "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@01.0.0"
    for p in (idle, load):
        real = p["adapters"][0]
        clone = json.loads(json.dumps(real))
        clone.update(description="NVIDIA GeForce RTX 4060 Ti",
                     hardware_identity=new, luid="0x0000000000012346",
                     displays=[])
        clone["pci"]["instance_id"] = real["pci"]["instance_id"][:-1] + "9"
        clone["pci"]["link"] = {"cur_speed_gen": 4, "cur_width": 8,
                                "max_speed_gen": 4, "max_width": 8}
        p["adapters"] = [real, clone]
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[1], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok


def test_bridge_chain_bound_across_captures():
    idle, load = pair()
    load["adapters"][0]["pci"]["parent_bridge_chain"] = \
        load["adapters"][0]["pci"]["parent_bridge_chain"][:1]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "same-boot tuples")


def test_bridge_chain_shape_enforced():
    for bad in (["x"], ["HTREE\\ROOT\\0"], ["ACPI\\PNP0A08\\0"]):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["parent_bridge_chain"] = list(bad)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "PCI resolved with bridge chain"), bad


def test_shared_immediate_parent_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["pci"]["parent_bridge_chain"] = list(
            p["adapters"][0]["pci"]["parent_bridge_chain"])
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "distinct immediate PCI parents")


def test_model_binding_enforced():
    # A 5070 Ti / a different silicon under the ruled description fails.
    for field, bad in (("device_id", "0x2F05"), ("vendor_id", "0x1002")):
        idle, load = pair()
        ident = ("VEN_1002" if field == "vendor_id" else "VEN_10DE") + \
            ("&DEV_2F05" if field == "device_id" else "&DEV_2F04") + \
            "&SUBSYS_214510DE&REV_A1@1.0.0"
        for p in (idle, load):
            a = p["adapters"][0]
            a["hardware_identity"] = ident
            a[field] = bad
            a["pci"]["instance_id"] = (
                "PCI\\" + ident.split("@")[0] + "\\4&1A2B3C4D&0&0008")
        op = operator("LAB-A")
        _rekey(op, LAB_A_IDS[0], ident)
        rows, ok = run("LAB-A", idle=idle, load=load, op=op)
        assert not ok and failed(rows, "model binding"), field
    idle, load = pair()                       # 8 GB VRAM on the 16 GB SKU
    for p in (idle, load):
        p["adapters"][1]["dedicated_vram_mb"] = 8192
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "model binding")


def test_description_swap_between_captures_fails():
    idle, load = pair()
    load["adapters"][0]["description"] = "NVIDIA GeForce RTX 5070 Ti"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "same-boot tuples")


def test_warp_with_real_silicon_fails():
    idle, load = pair()
    for p in (idle, load):
        ghost = adapter("Microsoft Basic Render Driver",
                        "VEN_10DE&DEV_2684&SUBSYS_00000000&REV_A1@3.0.0",
                        "0x0000000000034567", "4&99999999&0&0010",
                        4, 16, 0, port="10", vram=24564, resolved=False,
                        chain=0)
        ghost["software_adapter"] = True
        ghost["pci"]["instance_id"] = ""
        p["adapters"].append(ghost)
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "software adapters are WARP-only")


def test_real_warp_record_is_accepted():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"].append({
            "description": "Microsoft Basic Render Driver",
            "hardware_identity":
                "VEN_1414&DEV_008C&SUBSYS_00000000&REV_00@0.0.0",
            "luid": "0x0000000000000ABC", "vendor_id": "0x1414",
            "device_id": "0x008C", "subsys_id": "0x00000000",
            "revision": "0x00", "software_adapter": True,
            "dedicated_vram_mb": 0, "umd_version": "",
            "d3d12": {"feature_level": "unavailable",
                      "shader_model": "unavailable", "raytracing_tier": -1,
                      "mesh_shader_tier": -1, "uma": -1,
                      "cache_coherent_uma": -1,
                      "cross_adapter_row_major_texture_supported": -1},
            "pci": {"resolved": False, "instance_id": "", "bus": 0,
                    "device": 0, "function": 0,
                    "link": {"cur_speed_gen": -1, "cur_width": -1,
                             "max_speed_gen": -1, "max_width": -1},
                    "parent_bridge_chain": []},
            "displays": []})
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert ok, [r for r in rows if r[1] != "PASS"]


def test_same_boot_consistency_of_non_identity_fields():
    for mutate, needle in (
            (lambda p: p["adapters"][0].update(umd_version="31.0.15.5222"),
             "same-boot tuples"),
            (lambda p: p["adapters"][0].update(dedicated_vram_mb=12226),
             "same-boot tuples"),
            (lambda p: p["adapters"][0]["displays"].append(
                {"width": 1920, "height": 1080, "refresh_hz": 60.0}),
             "same-boot tuples"),
            (lambda p: p["host"].update(processors=8),
             "host block identical")):
        idle, load = pair()
        mutate(load)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, needle), needle


def test_probe_hash_pin_enforced():
    idle, load = pair()
    rows, ok = om.validate("LAB-A", idle, load, operator("LAB-A"), "ef" * 32)
    assert not ok and failed(rows, "probe binary hash pinned")
    rows, ok = om.validate("LAB-A", idle, load, operator("LAB-A"), None)
    assert not ok and failed(rows, "probe binary hash pinned")
    for p in (idle, load):
        p["probe_binary_sha256"] = "00" * 32
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok


def test_luid_and_instance_grammar():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["luid"] = "L1"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical luid")
    for inst in ("USB\\VID_046D&PID_C52B\\6&1", "X",
                 "PCI\\VEN_1002&DEV_7480&SUBSYS_E4521DA2&REV_C1\\4&1&0&8"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["instance_id"] = inst
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "instance path grammar"), inst


def test_placeholder_artifact_hashes_fail():
    op = operator("LAB-A")
    op["firmware"]["bios_image_sha256"] = op["firmware"][
        "settings_export_or_photos_sha256"]
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "artifact hashes plausible")
    op = operator("LAB-A")
    op["operating_system"]["system_image_sha256"] = PROBE_SHA
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "artifact hashes plausible")


def test_lab_a_occupied_slot_attestation():
    for bad in (True, None, "yes"):
        op = operator("LAB-A")
        op["attestations"]["pciex16_g5_2_empty"] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, "ruled occupied"), bad


def test_attach_map_extra_key_fails():
    op = operator("LAB-A")
    op["reviewer_classification"]["attach_by_identity"]["VEN_FFFF"] = "cpu"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "keyed exactly by observed identities")


def test_clock_band_verdict_enforced():
    for bad in ("outside historical band", "OUTSIDE band: 40% below"):
        op = operator("LAB-A")
        op["sanity"]["gpu_clock_band"] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok, bad


def test_idle_width_cannot_exceed_load_width():
    idle, load = pair()
    idle["adapters"][0]["pci"]["link"].update(cur_width=16)
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "idle width <= load width")


def test_identical_capture_timestamps_fail():
    load = probe("LAB-A", "load", when="2026-08-22T10:00:00Z")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "idle captured before load")


def test_luid_none_and_empty_adapter_fail_without_crash():
    idle, load = pair()
    load["adapters"][0]["luid"] = None
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical luid")
    idle, load = pair()
    load["adapters"][0] = {}
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok
    idle, load = pair()
    load["host"] = "BENCH01"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "host block identical")


def test_drift_parity_with_acceptance_rules():
    base = probe("LAB-A", "idle")
    cur = probe("LAB-A", "idle")                       # leading-zero suffix
    cur["adapters"][0]["hardware_identity"] = \
        "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@01.0.0"
    assert drift(base, cur)[0] == 2
    cur = probe("LAB-A", "idle")                       # shared b.d.f
    cur["adapters"][1]["hardware_identity"] = \
        "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.0"
    cur["adapters"][1]["pci"].update(bus=1, device=0, function=0)
    assert drift(base, cur)[0] == 2
    cur = probe("LAB-A", "idle")                       # WARP with real IDs
    ghost = adapter("Microsoft Basic Render Driver",
                    "VEN_10DE&DEV_2684&SUBSYS_00000000&REV_A1@3.0.0",
                    "0x0000000000034567", "4&9&0&0010", 4, 16, 0,
                    port="10", resolved=False, chain=0)
    ghost["software_adapter"] = True
    cur["adapters"].append(ghost)
    assert drift(base, cur)[0] == 2


# ---- adversarial round 6 (own refuters): canonical chains, plaintext
#      serials, same-bus slots, VRAM bands, WARP pins, hash entropy,
#      timestamps, UMD/display/luid grammar, description + subsystem
#      binding, UMA link shape, drift parity, crash sites

PORT08 = ("PCI\\VEN_1022&DEV_14DA&SUBSYS_14DA1022&REV_00"
          "\\3&11583659&0&08")


def test_noncanonical_immediate_parent_fails():
    real = pair()[0]["adapters"][0]["pci"]["parent_bridge_chain"]
    own = pair()[0]["adapters"][0]["pci"]["instance_id"]
    other = pair()[0]["adapters"][1]["pci"]["instance_id"]
    cases = {
        "pci-not-first": ["ACPI\\PNP0A08\\0"] + real,
        "lowercase-nibble": [PORT08.replace("DEV_14DA", "DEV_14da")] + real[1:],
        "trailing-backslash": [PORT08 + "\\"] + real[1:],
        "doubled-backslash": [PORT08.replace("\\3&", "\\\\3&")] + real[1:],
        "self-parent": [own] + real[1:],
        "other-adapter-as-parent": [other] + real[1:],
        "duplicate-elements": [real[0], real[0]] + real[1:],
        "riser-extra-hop": [PORT08.replace("&0&08", "&0&1F"), PORT08]
        + real[1:],
        "bare-prefix": ["PCI\\VEN_"] + real[1:],
    }
    for name, chain in cases.items():
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["parent_bridge_chain"] = list(chain)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok, name
        assert failed(rows, "PCI resolved with bridge chain") or \
            failed(rows, "distinct immediate PCI parents"), name


def test_plaintext_na_serial_fails():
    for bad in ("N/A", "TBD", "unknown", "0", "-", "CH1"):
        op = operator("LAB-A")
        op["identity"]["gpu_serials"][LAB_A_IDS[1]] = {"serial": bad}
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, "serial recorded"), bad


def test_same_bus_different_function_fails():
    idle, load = pair()
    new = "VEN_10DE&DEV_2805&SUBSYS_88E31043&REV_A1@1.0.1"
    for p in (idle, load):
        a = p["adapters"][1]
        a["hardware_identity"] = new
        a["pci"].update(bus=1, device=0, function=1)
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[1], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "distinct pci b.d.f")


def test_vram_band_enforced():
    for vram in (16303, 2 ** 62, 10999):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["dedicated_vram_mb"] = vram
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "model binding"), vram
    for vram in ("lots", True, None):
        idle, load = pair("LAB-B")
        for p in (idle, load):
            p["adapters"][1]["dedicated_vram_mb"] = vram
        rows, ok = run("LAB-B", idle=idle, load=load)
        assert not ok and failed(rows, "model binding"), vram


def _warp():
    return {
        "description": "Microsoft Basic Render Driver",
        "hardware_identity": "VEN_1414&DEV_008C&SUBSYS_00000000&REV_00@0.0.0",
        "luid": "0x0000000000000ABC", "vendor_id": "0x1414",
        "device_id": "0x008C", "subsys_id": "0x00000000", "revision": "0x00",
        "software_adapter": True, "dedicated_vram_mb": 0, "umd_version": "",
        "d3d12": {"feature_level": "unavailable", "shader_model": "unavailable",
                  "raytracing_tier": -1, "mesh_shader_tier": -1, "uma": -1,
                  "cache_coherent_uma": -1,
                  "cross_adapter_row_major_texture_supported": -1},
        "pci": {"resolved": False, "instance_id": "", "bus": 0, "device": 0,
                "function": 0,
                "link": {"cur_speed_gen": -1, "cur_width": -1,
                         "max_speed_gen": -1, "max_width": -1},
                "parent_bridge_chain": []},
        "displays": []}


def test_warp_pins_enforced():
    mutations = (
        lambda w: w["d3d12"].update(uma=0),
        lambda w: w["d3d12"].update(feature_level="12_2", raytracing_tier=3),
        lambda w: w.update(dedicated_vram_mb=False),
        lambda w: w["pci"]["link"].update(cur_speed_gen=-1.0),
        lambda w: w.update(device_id="0x2F04"),
        lambda w: w.update(luid="0x0000000000012345"),      # 5070's LUID
        lambda w: w["pci"].update(bus=1),
    )
    for m in mutations:
        idle, load = pair()
        for p in (idle, load):
            w = _warp()
            m(w)
            p["adapters"].append(w)
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok
    idle, load = pair()                                  # WARP only in load
    load["adapters"].append(_warp())
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "same-boot tuples")
    idle, load = pair()                                  # two WARPs
    for p in (idle, load):
        w2 = _warp()
        w2["luid"] = "0x0000000000000ABD"
        p["adapters"] += [_warp(), w2]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "at most one software adapter")


def test_low_entropy_hashes_fail():
    import hashlib as _h
    for bad in (_h.sha256(b"").hexdigest(), "1" * 64, "deadbeef" * 8,
                "0" * 63 + "1"):
        op = operator("LAB-A")
        op["firmware"]["bios_image_sha256"] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok, bad
    idle, load = pair()
    for p in (idle, load):
        p["probe_binary_sha256"] = "1" * 64
    rows, ok = om.validate("LAB-A", idle, load, operator("LAB-A"), "1" * 64)
    assert not ok and failed(rows, "probe binary hash present")


def test_noncanonical_timestamp_fails():
    load = probe("LAB-A", "load", when="2026-8-22T10:30:00Z")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "session block present")


def test_uppercase_expected_sha_accepted_via_cli():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "idle.json").write_text(json.dumps(probe("LAB-A", "idle")))
        (d / "load.json").write_text(json.dumps(
            probe("LAB-A", "load", when="2026-08-22T10:30:00Z")))
        (d / "op.json").write_text(json.dumps(operator("LAB-A")))
        r = subprocess.run(
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(d / "idle.json"),
             "--probe-load", str(d / "load.json"),
             "--operator", str(d / "op.json"),
             "--expected-probe-sha256", PROBE_SHA.upper()],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout


def test_umd_version_grammar_enforced():
    for bad in (None, "", "JUNK", "N/A"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["umd_version"] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "umd_version grammar"), bad


def test_display_entries_well_formed():
    for bad in ([dict(DISPLAY_4K144), None],
                [dict(DISPLAY_4K144), "x"],
                [dict(DISPLAY_4K144), dict(DISPLAY_4K144)],
                [dict(DISPLAY_4K144, extra=1)]):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["displays"] = json.loads(json.dumps(bad))
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "display entries well-formed"), bad


def test_impossible_luids_fail():
    for bad in ("0x0000000000000000", "0xFFFFFFFFFFFFFFFF"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["luid"] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "unique canonical luid"), bad


def test_description_binding_enforced():
    for desc in ("NVIDIA GeForce RTX 5070 Ti", "NVIDIA GeForce RTX 5070 SUPER",
                 "RTX 5070"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["description"] = desc
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "model binding"), desc


def test_subsystem_vendor_binding():
    idle, load = pair()
    new = "VEN_10DE&DEV_2F04&SUBSYS_21451043&REV_A1@1.0.0"   # ASUS on an FE
    for p in (idle, load):
        a = p["adapters"][0]
        a["hardware_identity"] = new
        a["subsys_id"] = "0x21451043"
        a["pci"]["instance_id"] = \
            "PCI\\VEN_10DE&DEV_2F04&SUBSYS_21451043&REV_A1\\4&1A2B3C4D&0&0008"
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[0], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "model binding")


def test_uma_link_shape_bound_across_captures():
    idle, load = pair("LAB-B")
    load["adapters"][1]["pci"]["link"] = {
        "cur_speed_gen": 4, "cur_width": 16, "max_speed_gen": 4,
        "max_width": 16}
    rows, ok = run("LAB-B", idle=idle, load=load)
    assert not ok and failed(rows, "same-boot tuples")


def test_drift_parity_round6():
    base = probe("LAB-A", "idle")
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["pci"]["resolved"] = False
    assert drift(base, cur)[0] == 2
    cur = probe("LAB-A", "idle")
    big = "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@999.30.7"
    cur["adapters"][0]["hardware_identity"] = big
    cur["adapters"][0]["pci"].update(bus=999, device=30, function=7)
    assert drift(json.loads(json.dumps(cur)), cur)[0] == 2
    cur = probe("LAB-A", "idle")
    cur["adapters"][1]["pci"]["parent_bridge_chain"] = list(
        cur["adapters"][0]["pci"]["parent_bridge_chain"])
    assert drift(base, cur)[0] == 2
    assert drift(base, "[" * 100000)[0] == 2


def test_crash_sites_round6():
    idle, load = pair()
    load["adapters"][0]["device_id"] = ["0x2F04"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok
    idle, load = pair()
    load["adapters"][0]["hardware_identity"] = ["x"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["pci"]["bus"] = [1]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["displays"] = [
            {"width": 3840, "height": 2160, "refresh_hz": 10 ** 400}]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok


# ---- adversarial round 7 (own refuters): '&'-padded PnP tails, all-PCI
#      chains, version "0", N/A reason quality, strict assembly time, bus 0
#      with a PCI hop, ACPI element form, drift chain comparison, --check /
#      --out / deep-nesting robustness

def test_ampersand_padded_parents_fail():
    own = pair()[0]["adapters"][0]["pci"]["instance_id"]
    other = pair()[0]["adapters"][1]["pci"]["instance_id"]
    for name, chain0 in (("shared+&", PORT08 + "&"), ("self+&", own + "&"),
                         ("other+&", other + "&"), ("amp-only", PORT08[:-2] + "&"),
                         ("double&", PORT08.replace("&0&08", "&&0&08")),
                         ("long-tail", PORT08[:-2] + "A" * 300)):
        idle, load = pair()
        for p in (idle, load):
            c = p["adapters"][1]["pci"]["parent_bridge_chain"]
            c[0] = chain0
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok, name
    idle, load = pair()                       # instance path itself padded
    for p in (idle, load):
        p["adapters"][0]["pci"]["instance_id"] += "&"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "instance path grammar")
    base = probe("LAB-A", "idle")             # drift parity
    cur = probe("LAB-A", "idle")
    cur["adapters"][1]["pci"]["parent_bridge_chain"][0] = PORT08 + "&"
    assert drift(base, cur)[0] == 2


def test_all_pci_chain_fails_without_crash():
    chain = [PORT08, PORT08.replace("&0&08", "&0&1F")]
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["pci"]["parent_bridge_chain"] = list(chain)
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "PCI resolved with bridge chain")
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["pci"]["parent_bridge_chain"] = list(chain)
    assert drift(probe("LAB-A", "idle"), cur)[0] == 2


def test_version_zero_and_na_reason_rejected():
    op = operator("LAB-A")
    op["software_fingerprint"]["nvidia_driver"] = "0"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "software_fingerprint.nvidia_driver")
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][0]["umd_version"] = "0"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "umd_version grammar")
    for reason in ("N/A", "0", "", "​"):
        op = operator("LAB-A")
        op["software_fingerprint"]["amd_driver"] = {"na": reason}
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, "software_fingerprint.amd_driver"), reason


def test_assembly_equal_to_idle_fails():
    op = operator("LAB-A")
    op["identity"]["assembly_completed_utc"] = "2026-08-22T10:00:00Z"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "assembly precedes captures")


def test_bus_zero_with_pci_hop_fails():
    idle, load = pair()
    new = "VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1@0.1.0"
    for p in (idle, load):
        a = p["adapters"][0]
        a["hardware_identity"] = new
        a["pci"].update(bus=0, device=1, function=0)
    op = operator("LAB-A")
    _rekey(op, LAB_A_IDS[0], new)
    rows, ok = run("LAB-A", idle=idle, load=load, op=op)
    assert not ok and failed(rows, "identity slot suffix matches")


def test_acpi_element_canonical_form():
    for bad in ("ACPI\\!!!", "ACPI\\pnp0a08\\0", "ACPI\\PNP0A08\\",
                "ACPI\\PNP0A08\\\\0"):
        idle, load = pair()
        for p in (idle, load):
            p["adapters"][0]["pci"]["parent_bridge_chain"][1] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "PCI resolved with bridge chain"), bad


def test_drift_detects_chain_change():
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["pci"]["parent_bridge_chain"][0] = \
        PORT08.replace("&0&08", "&0&1F")
    assert drift(probe("LAB-A", "idle"), cur)[0] == 1
    cur = probe("LAB-A", "idle")                       # riser hop inserted
    cur["adapters"][0]["pci"]["parent_bridge_chain"].insert(
        0, PORT08.replace("&0&08", "&0&1F"))
    assert drift(probe("LAB-A", "idle"), cur)[0] in (1, 2)


def test_check_out_and_deep_nesting_robustness():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        obs_path = _build_manifest(d)
        obs = json.loads(obs_path.read_text())
        obs["hashes"] = None
        obs_path.write_text(json.dumps(obs))
        r = _check(obs_path)
        assert r.returncode == 2 and "Traceback" not in r.stderr
        obs_path = _build_manifest(d)                    # sidecar = directory
        side = obs_path.parent / "obs.json.sha256"
        side.unlink(); side.mkdir()
        r = _check(obs_path)
        assert r.returncode != 0 and "Traceback" not in r.stderr
        deep = d / "deep.json"                           # 100k nesting
        deep.write_text("[" * 100000 + "]" * 100000)
        r = subprocess.run(
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(deep), "--probe-load", str(deep),
             "--operator", str(deep), "--expected-probe-sha256", PROBE_SHA],
            capture_output=True, text=True)
        assert r.returncode == 2 and "Traceback" not in r.stderr
        assert drift(probe("LAB-A", "idle"), "[" * 100000 + "]" * 100000)[0] == 2
        r = subprocess.run(                              # --out to a directory
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(d / "idle.json"),
             "--probe-load", str(d / "load.json"),
             "--operator", str(d / "op.json"),
             "--expected-probe-sha256", PROBE_SHA, "--out", str(d)],
            capture_output=True, text=True)
        assert r.returncode == 2 and "Traceback" not in r.stderr


# ---- round 8 (board): raw-JSON parser boundary — duplicate keys, non-
#      standard numbers, allow_nan=False output, verdict-consistent report
#      text, probe version pin 1.2.0

def _cli(*args):
    return subprocess.run([sys.executable, str(TOOL), *args],
                          capture_output=True, text=True)


def _write_trio(d, idle_text=None, load_text=None, op_text=None):
    d = pathlib.Path(d)
    (d / "idle.json").write_text(idle_text or json.dumps(probe("LAB-A", "idle")))
    (d / "load.json").write_text(load_text or json.dumps(
        probe("LAB-A", "load", when="2026-08-22T10:30:00Z")))
    (d / "op.json").write_text(op_text or json.dumps(operator("LAB-A")))
    return d


def _bench(d, out=False):
    args = ["--bench", "LAB-A", "--probe-idle", str(d / "idle.json"),
            "--probe-load", str(d / "load.json"),
            "--operator", str(d / "op.json"),
            "--expected-probe-sha256", PROBE_SHA]
    if out:
        args += ["--out", str(d / "obs.json")]
    return _cli(*args)


def _dup(text, key, value):
    # Inject a duplicate of `key` (first occurrence) with a different value.
    needle = f'"{key}":'
    assert needle in text
    return text.replace(needle, f'"{key}": {json.dumps(value)}, "{key}":', 1)


def test_duplicate_keys_rejected_at_every_level():
    idle = json.dumps(probe("LAB-A", "idle"))
    cases = {
        "top-level probe_version": _dup(idle, "probe_version", "x"),
        "session.session_id": _dup(idle, "session_id", "S9"),
        "host.processors": _dup(idle, "processors", 1),
        "adapter.luid": _dup(idle, "luid", "0x00000000000000AA"),
        "adapter.pci.bus": _dup(idle, "bus", 7),
        "link.cur_width": _dup(idle, "cur_width", 16),
        "duplicate-with-identical-value": _dup(
            idle, "probe_version", om.EXPECTED_PROBE_VERSION),
    }
    with tempfile.TemporaryDirectory() as d:
        for name, text in cases.items():
            dd = _write_trio(d, idle_text=text)
            r = _bench(dd)
            assert r.returncode == 2 and "Traceback" not in r.stderr, name
            (dd / "cur.json").write_text(text)
            r = _cli("--drift-topology", str(dd / "load.json"),
                     str(dd / "cur.json"))
            assert r.returncode == 2 and "Traceback" not in r.stderr, name
        op = json.dumps(operator("LAB-A"))
        for name, text in (("operator bench", _dup(op, "bench", "LAB-B")),
                           ("operator nested build",
                            _dup(op, "build", "26100.1"))):
            dd = _write_trio(d, op_text=text)
            r = _bench(dd)
            assert r.returncode == 2 and "Traceback" not in r.stderr, name
        obs_path = _build_manifest(d)                      # --check path
        obs_path.write_text(_dup(obs_path.read_text(), "bench", "LAB-B"))
        r = _check(obs_path)
        assert r.returncode == 2 and "Traceback" not in r.stderr


def test_non_standard_numbers_rejected():
    idle = json.dumps(probe("LAB-A", "idle"))
    op = json.dumps(operator("LAB-A"))
    with tempfile.TemporaryDirectory() as d:
        for token in ("NaN", "Infinity", "-Infinity", "1e400", "-1e400"):
            text = idle.replace('"processors": 16', f'"processors": {token}')
            assert text != idle
            dd = _write_trio(d, idle_text=text, load_text=text)
            r = _bench(dd, out=True)
            assert r.returncode == 2 and "Traceback" not in r.stderr, token
            assert not (dd / "obs.json").exists(), token
            (dd / "cur.json").write_text(text)
            r = _cli("--drift-topology", str(dd / "load.json"),
                     str(dd / "cur.json"))
            assert r.returncode == 2 and "Traceback" not in r.stderr, token
            otext = op.replace('"thermal_throttle_observed": false',
                               f'"thermal_throttle_observed": {token}')
            dd = _write_trio(d, op_text=otext)
            r = _bench(dd)
            assert r.returncode == 2 and "Traceback" not in r.stderr, token
        obs_path = _build_manifest(d)
        obs_path.write_text(obs_path.read_text().replace(
            '"processors": 16', '"processors": NaN', 1))
        r = _check(obs_path)
        assert r.returncode == 2 and "Traceback" not in r.stderr


def test_in_process_nan_singleton_fails_and_never_serializes():
    nan = float("nan")                    # one object, like json's NaN
    idle, load = pair()
    idle["host"]["memory_mb"] = nan
    load["host"]["memory_mb"] = nan
    assert idle["host"] == load["host"]   # identity shortcut: the trap
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "JSON numbers finite (idle)")
    op = operator("LAB-A")
    op["identity"]["extra"] = {"deep": [1, {"x": float("inf")}]}
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "JSON numbers finite (operator)")
    try:
        om.canonical_payload_sha256({"x": nan})
        assert False, "serialized NaN"
    except ValueError:
        pass


def test_pass_rows_have_verdict_consistent_detail():
    forbidden = ("failed", "fails", "differ", "disagree", "missing",
                 "is neither", "not allowed", "N/A recorded", "non-finite",
                 "control/surrogate", "never", "cannot", "must ", "not found",
                 "expected", "required", "only with", "accepted only",
                 "fail-closed", "rejected", "absent", "unresolved")
    for bench in ("LAB-A", "LAB-B"):
        rows, ok = run(bench)
        assert ok
        for name, verdict, detail in rows:
            assert verdict == "PASS"
            for word in forbidden:
                assert word not in detail, (bench, name, detail)
    # and FAIL rows never claim success
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z",
                 binary=hashlib.sha256(b"other").hexdigest())
    rows, ok = run("LAB-A", load=load)
    assert not ok
    for name, verdict, detail in rows:
        if verdict == "FAIL":
            assert detail not in ("identical", "present", "clean",
                                  "all finite"), (name, detail)


def test_probe_version_pinned_1_2_0_everywhere():
    assert om.EXPECTED_PROBE_VERSION == "constellation-probe/1.2.0"
    root = pathlib.Path(__file__).resolve().parent.parent
    cpp = (root / "tools" / "probe" / "constellation_probe.cpp").read_text()
    assert 'kProbeVersion = "constellation-probe/1.2.0"' in cpp
    assert "1.1.0" not in cpp.split("kProbeVersion")[1][:200]
    readme = (root / "tools" / "probe" / "README.md").read_text()
    assert "constellation-probe/1.2.0" in readme
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z",
                 version="constellation-probe/1.1.0")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "expected probe version")


def test_control_and_surrogate_strings_rejected():
    # In-process rows (no crash, no PASS) and CLI exit 2 on every path.
    for bad in ("S\x001", "S\ud8001", "S\x7f", "S\x85"):
        idle, load = pair()
        for p in (idle, load):
            p["session"]["session_id"] = bad
        rows, ok = run("LAB-A", idle=idle, load=load)
        assert not ok and failed(rows, "free of control/surrogate"), repr(bad)
    idle = json.dumps(probe("LAB-A", "idle"))
    with tempfile.TemporaryDirectory() as d:
        for label, text in (("nul", idle.replace('"S1"', '"S\\u00001"')),
                            ("surrogate", idle.replace('"S1"', '"S\\ud8001"')),
                            ("nul-in-key", idle.replace('"schema"',
                                                        '"sch\\u0000ema"'))):
            dd = _write_trio(d, idle_text=text)
            r = _bench(dd)
            assert r.returncode == 2 and "Traceback" not in r.stderr, label
            (dd / "cur.json").write_text(text)
            r = _cli("--drift-topology", str(dd / "load.json"),
                     str(dd / "cur.json"))
            assert r.returncode == 2 and "Traceback" not in r.stderr, label
        obs_path = _build_manifest(d)
        obs_path.write_text(obs_path.read_text().replace(
            '"LAB-A"', '"LAB\\u0000-A"', 1))
        r = _check(obs_path)
        assert r.returncode == 2 and "Traceback" not in r.stderr


def test_version_literal_unique_across_files():
    root = pathlib.Path(__file__).resolve().parent.parent
    lit = re.compile(r"constellation-probe/\d+\.\d+\.\d+")
    for rel in ("tools/observed_manifest.py", "tools/probe/constellation_probe.cpp",
                "tools/probe/README.md"):
        found = set(lit.findall((root / rel).read_text()))
        assert found == {om.EXPECTED_PROBE_VERSION}, (rel, found)


def _nested(k):
    top = cur = []
    for _ in range(k - 1):
        nxt = []
        cur.append(nxt)
        cur = nxt
    return top


def test_depth_headroom_roundtrips_own_output():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for k, expect in ((62, 0), (63, 2)):       # probe depth 1 + k
            idle = probe("LAB-A", "idle"); idle["junk"] = _nested(k)
            load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z")
            load["junk"] = _nested(k)
            dd = _write_trio(d, idle_text=json.dumps(idle),
                             load_text=json.dumps(load))
            for stale in ("obs.json", "obs.json.sha256"):
                if (dd / stale).exists():
                    (dd / stale).unlink()
            r = _bench(dd, out=True)
            assert r.returncode == expect and "Traceback" not in r.stderr, k
            if expect == 0:
                assert _check(dd / "obs.json").returncode == 0, k
            else:
                assert not (dd / "obs.json").exists()


def test_report_printing_survives_ascii_stdout():
    import os
    env = dict(os.environ, PYTHONIOENCODING="ascii")
    with tempfile.TemporaryDirectory() as d:
        idle = probe("LAB-A", "idle"); idle["host"]["note"] = "😀 é"
        load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z")
        load["host"]["note"] = "😀 é"
        dd = _write_trio(d, idle_text=json.dumps(idle, ensure_ascii=False),
                         load_text=json.dumps(load, ensure_ascii=False))
        r = subprocess.run(
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(dd / "idle.json"),
             "--probe-load", str(dd / "load.json"),
             "--operator", str(dd / "op.json"),
             "--expected-probe-sha256", PROBE_SHA, "--out",
             str(dd / "obs.json")], capture_output=True, text=True, env=env)
        assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr
        text = json.dumps(idle, ensure_ascii=False).replace(
            '"note"', '"é": 1, "é"', 1)
        dd = _write_trio(d, idle_text=text)
        r = subprocess.run(
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(dd / "idle.json"),
             "--probe-load", str(dd / "load.json"),
             "--operator", str(dd / "op.json"),
             "--expected-probe-sha256", PROBE_SHA],
            capture_output=True, text=True, env=env)
        assert r.returncode == 2 and "Traceback" not in r.stderr, r.stderr


# ---- mutation-survival gaps found by the test-gap hunter

def test_negotiated_link_downshift_fails():
    idle, load = pair()
    load["adapters"][0]["pci"]["link"] = {"cur_speed_gen": 1, "cur_width": 1}
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "negotiated under load")


def test_attestation_false_fails():
    op = operator("LAB-A")
    op["attestations"]["m2_2_empty"] = False
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "attestation: m2_2_empty")


def test_sanity_verdict_negatives():
    for field, bad, needle in (
            ("spinning_cube_copy_loop_result", "fail", "sanity workload"),
            ("thermal_throttle_observed", True, "thermal throttling"),
            ("device_removal_or_validation_error", True, "device removal")):
        op = operator("LAB-A")
        op["sanity"][field] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, needle), field


def test_uma_expectation_fails():
    idle, load = pair("LAB-B")
    for p in (idle, load):
        p["adapters"][1]["d3d12"]["uma"] = 0
    rows, ok = run("LAB-B", idle=idle, load=load)
    assert not ok and failed(rows, "UMA architecture")


def test_adapter_count_mismatch_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"] = p["adapters"][:1]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "distinct hardware adapters")


def test_adapter_missing_description_fails():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["description"] = "Mystery Device"
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "adapter present")


def test_attach_wrong_classification_fails():
    op = operator("LAB-A")
    op["reviewer_classification"]["attach_by_identity"][LAB_A_IDS[1]] = \
        "chipset"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "attach classification")


def test_validate_rejects_wrong_probe_schema():
    idle = probe("LAB-A", "idle")
    idle["schema"] = "somebody-elses-schema/9"
    rows, ok = run("LAB-A", idle=idle)
    assert not ok and failed(rows, "probe schema (idle)")


def test_session_block_negatives():
    for mutate in (lambda s: s.pop("session_id"),
                   lambda s: s.update(captured_utc="yesterday-ish"),
                   lambda s: s.update(host_name="")):
        idle = probe("LAB-A", "idle")
        mutate(idle["session"])
        rows, ok = run("LAB-A", idle=idle)
        assert not ok and failed(rows, "session block present")


def test_session_nondict_fails():
    idle = probe("LAB-A", "idle")
    idle["session"] = "S1/idle/BENCH01"
    rows, ok = run("LAB-A", idle=idle)
    assert not ok and failed(rows, "session block present")


def test_probe_binary_hash_missing_in_both_fails():
    idle, load = pair()
    del idle["probe_binary_sha256"]
    del load["probe_binary_sha256"]
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "probe binary hash present")


def test_probe_os_build_operator_cross_record_row():
    op = operator("LAB-A")
    op["operating_system"]["build"] = "26200.9999"
    rows, ok = run("LAB-A", op=op)
    assert not ok and failed(rows, "pinned OS build")
    assert failed(rows, "probe os_build matches operator record")


def test_load_before_idle_fails():
    idle = probe("LAB-A", "idle", when="2026-08-22T10:30:00Z")
    load = probe("LAB-A", "load", when="2026-08-22T10:00:00Z")
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "idle captured before load")


def test_os_edition_and_version_pins():
    for field, bad, needle in (("edition", "Windows 11 Home",
                                "pinned OS edition"),
                               ("version", "24H2", "pinned OS version")):
        op = operator("LAB-A")
        op["operating_system"][field] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, needle), field


def test_enum_unhashable_value_fails_without_crash():
    for bad in ({"na": ""}, ["enabled"]):
        op = operator("LAB-A")
        op["system_state"]["vrr_state"] = bad
        rows, ok = run("LAB-A", op=op)
        assert not ok and failed(rows, "system_state.vrr_state"), bad


def test_null_pci_fails_without_crash():
    idle, load = pair()
    for p in (idle, load):
        p["adapters"][1]["pci"] = None
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "unique canonical pci.instance_id")


# ---- session binding

def test_swapped_conditions_fail():
    idle = probe("LAB-A", "load")
    load = probe("LAB-A", "idle", when="2026-08-22T10:30:00Z")
    rows, ok = run("LAB-A", idle=idle, load=load)
    assert not ok and failed(rows, "condition binding")


def test_cross_session_fails():
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z", session="S2")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "same acceptance session")


def test_cross_host_fails():
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z", host="OTHER")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "same host")


def test_stale_capture_fails():
    load = probe("LAB-A", "load", when="2026-08-25T10:00:00Z")
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "session window")


def test_different_probe_binary_fails():
    load = probe("LAB-A", "load", when="2026-08-22T10:30:00Z",
                 binary="ef" * 32)
    rows, ok = run("LAB-A", load=load)
    assert not ok and failed(rows, "same probe binary")


# ---- hash convention (round-trip through the real CLI)

def test_canonical_hash_roundtrip_and_detached_file():
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        (d / "idle.json").write_text(json.dumps(probe("LAB-A", "idle")))
        (d / "load.json").write_text(json.dumps(
            probe("LAB-A", "load", when="2026-08-22T10:30:00Z")))
        (d / "op.json").write_text(json.dumps(operator("LAB-A")))
        r = subprocess.run(
            [sys.executable, str(TOOL), "--bench", "LAB-A",
             "--probe-idle", str(d / "idle.json"),
             "--probe-load", str(d / "load.json"),
             "--operator", str(d / "op.json"),
             "--expected-probe-sha256", PROBE_SHA,
             "--out", str(d / "obs.json")],
            capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        assert (d / "obs.json.sha256").exists()
        chk = subprocess.run(
            [sys.executable, str(TOOL), "--check", str(d / "obs.json")],
            capture_output=True, text=True)
        assert chk.returncode == 0, chk.stdout
        obs = json.loads((d / "obs.json").read_text())
        obs["bench"] = "LAB-B"
        (d / "obs.json").write_text(json.dumps(obs, indent=1, sort_keys=True))
        chk2 = subprocess.run(
            [sys.executable, str(TOOL), "--check", str(d / "obs.json")],
            capture_output=True, text=True)
        assert chk2.returncode != 0


def _build_manifest(d):
    d = pathlib.Path(d)
    (d / "idle.json").write_text(json.dumps(probe("LAB-A", "idle")))
    (d / "load.json").write_text(json.dumps(
        probe("LAB-A", "load", when="2026-08-22T10:30:00Z")))
    (d / "op.json").write_text(json.dumps(operator("LAB-A")))
    r = subprocess.run(
        [sys.executable, str(TOOL), "--bench", "LAB-A",
         "--probe-idle", str(d / "idle.json"),
         "--probe-load", str(d / "load.json"),
         "--operator", str(d / "op.json"),
         "--expected-probe-sha256", PROBE_SHA, "--out", str(d / "obs.json")],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return d / "obs.json"


def _check(path):
    return subprocess.run(
        [sys.executable, str(TOOL), "--check", str(path)],
        capture_output=True, text=True)


def test_canonical_hash_check_isolated():
    # Edit the payload but REGENERATE the detached hash over the new bytes:
    # only the canonical-payload check can catch the tamper.
    with tempfile.TemporaryDirectory() as d:
        obs_path = _build_manifest(d)
        obs = json.loads(obs_path.read_text())
        obs["bench"] = "LAB-B"
        obs_path.write_text(json.dumps(obs, indent=1, sort_keys=True))
        digest = om.sha256_file(str(obs_path))
        (obs_path.parent / "obs.json.sha256").write_text(
            f"{digest}  {obs_path}\n")
        r = _check(obs_path)
        assert r.returncode != 0
        assert "canonical_payload_sha256: FAIL" in r.stdout


def test_detached_hash_check_isolated():
    # Leave the payload untouched; corrupt only the sidecar.
    with tempfile.TemporaryDirectory() as d:
        obs_path = _build_manifest(d)
        (obs_path.parent / "obs.json.sha256").write_text(
            ("0" * 64) + f"  {obs_path}\n")
        r = _check(obs_path)
        assert r.returncode != 0
        assert "detached final-bytes hash: FAIL" in r.stdout


def test_missing_sidecar_fails():
    with tempfile.TemporaryDirectory() as d:
        obs_path = _build_manifest(d)
        (obs_path.parent / "obs.json.sha256").unlink()
        r = _check(obs_path)
        assert r.returncode != 0
        assert "MISSING" in r.stdout


# ---- v2 ruling: parsing drift check (replaces the fail-open C++ text scan)

def drift(baseline_obj_or_text, current_obj_or_text):
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        for name, content in (("base.json", baseline_obj_or_text),
                              ("cur.json", current_obj_or_text)):
            text = (content if isinstance(content, str)
                    else json.dumps(content))
            (d / name).write_text(text)
        r = subprocess.run(
            [sys.executable, str(TOOL), "--drift-topology",
             str(d / "base.json"), str(d / "cur.json")],
            capture_output=True, text=True)
        return r.returncode, r.stdout


def test_drift_match_passes():
    code, out = drift(probe("LAB-A", "idle"),
                      probe("LAB-A", "idle", session="S9",
                            when="2026-08-23T10:00:00Z"))
    assert code == 0, out
    assert "TOPOLOGY-ONLY" in out


def test_drift_detects_changed_instance_path():
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["pci"]["instance_id"] = (
        "PCI\\VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1\\4&5AAAAAAA&0&0008")
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 1


def test_drift_rejects_malformed_json():
    code, _ = drift(probe("LAB-A", "idle"), "{ this is not json")
    assert code == 2


def test_drift_rejects_wrong_schema():
    cur = probe("LAB-A", "idle")
    cur["schema"] = "somebody-elses-schema/9"
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 2


def test_drift_rejects_duplicate_identities():
    cur = probe("LAB-A", "idle")
    cur["adapters"][1]["hardware_identity"] = \
        cur["adapters"][0]["hardware_identity"]
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 2


def test_drift_ignores_injected_matching_strings():
    # The v1 text scan could be defeated by planting identity-shaped strings
    # anywhere in the file. The parser only reads adapter fields.
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["pci"]["instance_id"] = (
        "PCI\\VEN_10DE&DEV_2F04&SUBSYS_214510DE&REV_A1\\4&5AAAAAAA&0&0008")
    cur["adapters"][0]["description"] += \
        '  "instance_id": "PCI\\VEN_10DE&DEV_2F04\\A1"'
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 1


def test_drift_rejects_whitespace_perturbed_duplicates():
    cur = probe("LAB-A", "idle")
    real = cur["adapters"][0]
    clone = json.loads(json.dumps(real))
    for field in ("luid", "hardware_identity"):
        clone[field] = real[field] + " "
    clone["pci"]["instance_id"] = real["pci"]["instance_id"] + " "
    cur["adapters"] = [real, clone]
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 2


def test_drift_luids_not_compared_across_boots():
    # LUIDs are per-boot; a rebooted machine with identical topology must PASS.
    cur = probe("LAB-A", "idle")
    cur["adapters"][0]["luid"] = "0x00000000AAAA0001"
    cur["adapters"][1]["luid"] = "0x00000000AAAA0002"
    code, _ = drift(probe("LAB-A", "idle"), cur)
    assert code == 0


def test_drift_rejects_empty_topology():
    # Two captures that agree on ZERO hardware adapters must not compare
    # [] == [] into a PASS.
    empty = probe("LAB-A", "idle")
    for a in empty["adapters"]:
        a["software_adapter"] = True
    code, _ = drift(empty, json.loads(json.dumps(empty)))
    assert code == 2


def test_drift_rejects_container_confusion():
    # Corrupt container types must exit 2 (invalid input), never crash into
    # exit 1 (the code that means "drift detected").
    for mutate in (lambda p: p.update(adapters="two GPUs, trust me"),
                   lambda p: p.update(adapters=[1, 2]),
                   lambda p: p["adapters"][0].update(pci="resolved"),
                   lambda p: p["adapters"][0].update(software_adapter="no")):
        cur = probe("LAB-A", "idle")
        mutate(cur)
        code, out = drift(probe("LAB-A", "idle"), cur)
        assert code == 2, (code, out)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} tests passed")
