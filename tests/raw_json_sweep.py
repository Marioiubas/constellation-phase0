#!/usr/bin/env python3
"""Raw-byte JSON adversarial sweep for tools/observed_manifest.py.

The object-level mutation sweeps could not see raw-text ambiguity (duplicate
keys, non-standard numbers, encoding tricks) because they mutated already-
parsed objects. This sweep mutates the serialized TEXT of the passing
fixtures and drives the real CLI (--bench, --drift-topology, --check).

Must-reject classes must exit 2 with no traceback; control classes
(semantically identical re-serializations) must exit 0. Exit status of this
script is nonzero on any violation.  Run: python3 tests/raw_json_sweep.py
"""
import json
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import test_observed_manifest as t  # noqa: E402

TOOL = t.TOOL
TOKENS = ("NaN", "Infinity", "-Infinity", "1e400", "-1e400", "1E400")


def conflict(v):
    # A value of a different shape/content for a conflicting duplicate key.
    if isinstance(v, str):
        return '"x-dup"'
    if isinstance(v, bool):
        return "false" if v else "true"
    if isinstance(v, (int, float)):
        return "0"
    if isinstance(v, dict):
        return "{}"
    if isinstance(v, list):
        return "[]"
    return '"x"'


def ser(obj, dup_path=None, num_path=None, token=None, path="$",
        conflicting=False):
    """Serialize with an optional duplicated first key at dup_path (identical
    value, or a conflicting one) or a raw number token at num_path."""
    if isinstance(obj, dict):
        items = []
        for i, (k, v) in enumerate(obj.items()):
            sub = ser(v, dup_path, num_path, token, f"{path}.{k}", conflicting)
            if i == 0 and path == dup_path:
                items.append(f"{json.dumps(k)}: "
                             f"{conflict(v) if conflicting else sub}")
            items.append(f"{json.dumps(k)}: {sub}")
        return "{" + ", ".join(items) + "}"
    if isinstance(obj, list):
        return "[" + ", ".join(
            ser(v, dup_path, num_path, token, f"{path}[{i}]", conflicting)
            for i, v in enumerate(obj)) + "]"
    if path == num_path:
        return token
    return json.dumps(obj)


def paths(obj, path="$", want="dict"):
    out = []
    if isinstance(obj, dict):
        if want == "dict":
            out.append(path)
        for k, v in obj.items():
            out += paths(v, f"{path}.{k}", want)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += paths(v, f"{path}[{i}]", want)
    elif want == "num" and isinstance(obj, (int, float)) \
            and not isinstance(obj, bool):
        out.append(path)
    elif want == "str" and isinstance(obj, str):
        out.append(path)
    return out


def run(args):
    r = subprocess.run([sys.executable, str(TOOL), *args],
                       capture_output=True, text=True)
    return r.returncode, ("Traceback" in r.stderr)


def main():
    idle = t.probe("LAB-A", "idle")
    load = t.probe("LAB-A", "load", when="2026-08-22T10:30:00Z")
    op = t.operator("LAB-A")
    violations, total = [], 0
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        base = {"idle": d / "idle.json", "load": d / "load.json",
                "op": d / "op.json", "cur": d / "cur.json"}
        base["idle"].write_text(json.dumps(idle))
        base["load"].write_text(json.dumps(load))
        base["op"].write_text(json.dumps(op))
        bench = ["--bench", "LAB-A", "--probe-idle", str(base["idle"]),
                 "--probe-load", str(base["load"]), "--operator",
                 str(base["op"]), "--expected-probe-sha256", t.PROBE_SHA]
        obs = t._build_manifest(d)
        obs_text = obs.read_text()

        def expect(label, text, target, code):
            nonlocal total
            total += 1
            if target == "idle":
                base["idle"].write_text(text)
                rc, tb = run(bench)
                base["idle"].write_text(json.dumps(idle))
            elif target == "op":
                base["op"].write_text(text)
                rc, tb = run(bench)
                base["op"].write_text(json.dumps(op))
            elif target == "drift":
                base["cur"].write_text(text)
                rc, tb = run(["--drift-topology", str(base["load"]),
                              str(base["cur"])])
            else:
                obs.write_text(text)
                rc, tb = run(["--check", str(obs)])
                obs.write_text(obs_text)
            if rc != code or tb:
                violations.append((label, target, rc, tb))

        # 1. duplicate keys at EVERY object path (probe, operator, and a
        #    spread of manifest paths for --check), identical AND conflicting
        for p in paths(idle):
            for conf in (False, True):
                tag = "dup-key-conflict" if conf else "dup-key"
                txt = ser(idle, dup_path=p, conflicting=conf)
                expect(f"{tag}@{p}", txt, "idle", 2)
                expect(f"{tag}@{p}", txt, "drift", 2)
        for p in paths(op):
            for conf in (False, True):
                tag = "dup-key-conflict" if conf else "dup-key"
                expect(f"{tag}@{p}", ser(op, dup_path=p, conflicting=conf),
                       "op", 2)
        obs_obj = json.loads(obs_text)
        allp = paths(obs_obj)
        for p in allp[::max(1, len(allp) // 30)]:
            expect(f"dup-key-conflict@{p}",
                   ser(obs_obj, dup_path=p, conflicting=True), "check", 2)
        # 2. non-standard numbers at EVERY numeric leaf; the operator record
        #    has no numeric leaves by contract, so the tokens are injected in
        #    place of its STRING leaves (the parser must reject regardless)
        for p in paths(idle, want="num"):
            for tok in TOKENS:
                expect(f"{tok}@{p}", ser(idle, num_path=p, token=tok),
                       "idle", 2)
            expect(f"NaN@{p}", ser(idle, num_path=p, token="NaN"), "drift", 2)
        assert not paths(op, want="num"), "operator contract has no numbers"
        for p in paths(op, want="str"):
            for tok in TOKENS:
                expect(f"{tok}@{p}", ser(op, num_path=p, token=tok), "op", 2)
        nump = paths(obs_obj, want="num")
        for p in nump[::max(1, len(nump) // 30)]:
            expect(f"NaN@{p}", ser(obs_obj, num_path=p, token="NaN"),
                   "check", 2)
        # 3. structural / encoding classes
        text = json.dumps(idle)
        structural = {
            "utf8-bom": "﻿" + text,
            "trailing-garbage": text + "x",
            "second-document": text + text,
            "trailing-comma": text[:-1] + ",}",
            "comment": "// c\n" + text,
            "single-quotes": text.replace('"schema"', "'schema'", 1),
            "leading-zero-int": text.replace('"processors": 16',
                                             '"processors": 016'),
            "hex-int": text.replace('"processors": 16', '"processors": 0x10'),
            "plus-sign": text.replace('"processors": 16', '"processors": +16'),
            "bare-dot-float": text.replace('"processors": 16',
                                           '"processors": 16.'),
            "nul-in-string": text.replace('"S1"', '"S\\u00001"'),
            "lone-surrogate": text.replace('"S1"', '"S\\ud8001"'),
            "empty": "", "null": "null", "array": "[]", "string": '"x"',
            "deep": "[" * 100000 + "]" * 100000,
            "invalid-utf8": None,
        }
        for label, txt in structural.items():
            if txt is None:
                base["idle"].write_bytes(b'{"schema": "\xff"}')
                rc, tb = run(bench)
                base["idle"].write_text(json.dumps(idle))
                total += 1
                if rc != 2 or tb:
                    violations.append((label, "idle", rc, tb))
                continue
            expect(label, txt, "idle", 2)
            expect(label, txt, "drift", 2)
        # 4. controls: semantically identical text must still PASS
        controls = {
            "minified": json.dumps(idle, separators=(",", ":")),
            "indented": json.dumps(idle, indent=4),
            "key-order-reversed": json.dumps(
                {k: idle[k] for k in reversed(list(idle))}),
            "unicode-escaped": text.replace('"S1"', '"\\u0053\\u0031"'),
            "crlf": text.replace(", ", ",\r\n"),
        }
        for label, txt in controls.items():
            expect(f"control:{label}", txt, "idle", 0)
            expect(f"control:{label}", txt, "drift", 0)
    print(f"raw-JSON sweep: {total} cases, {len(violations)} violation(s)")
    for v in violations:
        print("  VIOLATION", v)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
