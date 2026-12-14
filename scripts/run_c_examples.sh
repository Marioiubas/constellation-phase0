#!/bin/sh
# A7: build the C ABI library, compile every C example in examples/c/ with
# clang against include/constellation.h, run each one and require exit 0.
# The same programs also run under `cargo test -p constellation-ffi --test c_abi`.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CC="${CC:-clang}"
OUT="${TMPDIR:-/tmp}/constellation-c-examples"
cargo build --manifest-path "$ROOT/Cargo.toml" -p constellation-ffi
LIB="$ROOT/target/debug"
mkdir -p "$OUT"
EXTRA=""
case "$(uname -s)" in Linux) EXTRA="-lm -lpthread -ldl" ;; esac
for name in devices smoke fault; do
    echo "== $name.c"
    # shellcheck disable=SC2086
    "$CC" -std=c11 -Wall -Wextra -Werror -O1 -I "$ROOT/include" \
        "$ROOT/examples/c/$name.c" -o "$OUT/$name" \
        -L "$LIB" -lconstellation_ffi "-Wl,-rpath,$LIB" $EXTRA
    "$OUT/$name"
    echo "== $name: exit 0"
done
echo "all C examples passed"
