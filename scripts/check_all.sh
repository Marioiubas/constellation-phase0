#!/bin/sh
# Runs every acceptance check that can run on the development Mac, in order,
# and stops at the first failure. See docs/runtime/STATUS.md for what each
# step proves and what it cannot prove.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
step() { echo; echo "=== $*"; }

# e17169a is the Phase 0 commit on main ("Project Constellation Phase 0:
# program record, simulators, probe and validator"). Comparing against it
# (not HEAD) also catches a later commit that changes a frozen file.
PHASE0_COMMIT=e17169a

step "A13 Phase 0 frozen digests (8 named in A13, all 39 frozen files) + no diff against $PHASE0_COMMIT"
# The 8 digests named in acceptance criterion A13, inline so they cannot
# drift with the (mutable) digest file below.
shasum -a 256 -c <<'DIGESTS'
f421928e5e14dd7934956391b7a3af6cca2880a61b52b39d8db7c4bd1ed01f5b  tools/observed_manifest.py
29755aa4330f28772f6ee6baee2aae20495b16ffc1a429fcdce25371ad393bd1  tests/test_observed_manifest.py
66ad405da01b52fe29e4c619ff1e3d7749888b027b8b528a42d432f10c5e3fde  tests/raw_json_sweep.py
6b748b70eba244874e835322238dec88a7cef932fda644e9efe9b082b4c1f002  tools/probe/constellation_probe.cpp
bba70ac10605f4f75b796c9b091ddd0e31332638d00f8122405596cfca29534d  tools/probe/CMakeLists.txt
2389b96cba1b6d4199352c8389ff433cf416021943d8b2c2559b242da8f60235  tools/probe/README.md
4520cc5c5f16b83b125de5423c0096005041f74054d6418583342f9b00a12a18  tools/probe/bench_acceptance.ps1
6ad4bd5f69ba66dd759a2399fedaad5848e2c12c59a7cedff506fc41b3f6b637  docs/phase0/source-freeze-round8-v3.yaml
DIGESTS
shasum -a 256 -c scripts/phase0_digests.sha256
git diff --exit-code "$PHASE0_COMMIT" -- docs/phase0 tools src results tests
# No extra file (untracked OR ignored) inside the frozen trees; Python
# bytecode caches and Finder metadata are the only tolerated leftovers.
EXTRA="$(git status --porcelain --untracked-files=all --ignored -- \
    docs/phase0 tools/probe tools/observed_manifest.py src results tests \
    | grep -v -e '__pycache__/' -e '\.DS_Store$' || true)"
if [ -n "$EXTRA" ]; then
    echo "unexpected files in frozen Phase 0 paths:"; echo "$EXTRA"; exit 1
fi
# The tracked files under the frozen trees are exactly the digest list.
git ls-files docs/phase0 tools src results tests | sort > "${TMPDIR:-/tmp}/cst-frozen-tracked.txt"
awk '{print $2}' scripts/phase0_digests.sha256 | sort > "${TMPDIR:-/tmp}/cst-frozen-digests.txt"
diff "${TMPDIR:-/tmp}/cst-frozen-tracked.txt" "${TMPDIR:-/tmp}/cst-frozen-digests.txt"

step "A1 build / fmt / clippy / test"
cargo build --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

step "A2/A10 portable WGSL kernels executed on the Apple GPU via naga MSL"
cargo test -p constellation-vulkan --features metal-check --test wgsl_on_metal

step "A9 cross-target checks"
rustup target add x86_64-pc-windows-msvc x86_64-unknown-linux-gnu
cargo check --workspace --all-targets --target x86_64-pc-windows-msvc
cargo check --workspace --all-targets --target x86_64-unknown-linux-gnu

step "A7 C ABI examples"
sh scripts/run_c_examples.sh

step "A8 Python module + pytest + experiment"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install maturin pytest numpy
fi
(cd python && VIRTUAL_ENV="$ROOT/.venv" ../.venv/bin/maturin develop --release)
.venv/bin/python -m pytest python/tests -q -rs -p no:cacheprovider
# The real NeuralSurgeon path (skipped above without it on PYTHONPATH):
# with CST_REQUIRE_NS=1 a missing import FAILS instead of skipping.
NS_SRC="${NS_SRC:-$HOME/ns-bench/src}"
if [ -d "$NS_SRC/neuralsurgeon" ]; then
    # NeuralSurgeon imports both; a fresh .venv has neither.
    .venv/bin/python -c 'import torch, pyarrow' 2>/dev/null \
        || .venv/bin/pip install torch pyarrow
    CST_REQUIRE_NS=1 PYTHONPATH="$NS_SRC" .venv/bin/python -m pytest \
        python/tests/test_neuralsurgeon.py -q -rs -p no:cacheprovider
else
    echo "NeuralSurgeon source not found at $NS_SRC: real integration not exercised"
fi
.venv/bin/python python/experiments/admission_sweep.py --sizes 4,16,64,160,256 \
    --repeats 3 --out "${TMPDIR:-/tmp}/constellation-sweep.json"

step "A12 CLI"
B=target/debug/constellation
"$B" devices
"$B" run --demo
"$B" bench
"$B" mesh-tags

echo
echo "all checks passed"
