#!/bin/sh
# Runs every acceptance check that can run on the development Mac, in order,
# and stops at the first failure. See docs/runtime/STATUS.md for what each
# step proves and what it cannot prove.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
step() { echo; echo "=== $*"; }

step "A13 Phase 0 frozen digests (all 39 frozen files) + no diff against HEAD"
shasum -a 256 -c scripts/phase0_digests.sha256
git diff --exit-code HEAD -- docs/phase0 tools src results tests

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
