#!/usr/bin/env bash
# Builds the harness and the program `constellation` of one commit: build.sh COMMIT FOLDER
# COMMIT is one of the two that known.json has. FOLDER must not exist. Nothing in the checkout is changed.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: build.sh COMMIT FOLDER" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
commit=$(git -C "$here" rev-parse --verify "$1^{commit}")
case $commit in
  0a79ab6d9687f99741bb6ffa5a01f73dfde3a4a3) features=() ;;
  f38e3d111df76e4ca9e20c4e5602845df4f098de) features=(--features repaired) ;;
  *) echo "known.json knows nothing about $commit" >&2; exit 2 ;;
esac
[ ! -e "$2" ] || { echo "$2 is there already" >&2; exit 2; }
mkdir -p "$2/source" "$2/harness"
build=$(cd "$2" && pwd)

# From the top: in a subfolder git would archive only that subfolder.
git -C "$(git -C "$here" rev-parse --show-toplevel)" archive --format=tar "$commit" | tar -x -C "$build/source"
cp -R "$here/Cargo.toml" "$here/Cargo.lock" "$here/src" "$build/harness/"
# The last commit that changed this folder, or HEAD with a mark if it has changes that are in no commit.
harness=$(git -C "$here" log -1 --format=%H -- "$here")
if [ -z "$harness" ] || [ -n "$(git -C "$here" status --porcelain -- "$here")" ]; then
  echo "note: the harness has changes that are in no commit" >&2
  harness=0000000000000000000000000000000000000000
fi
printf '{"constellation": "%s", "harness": "%s"}\n' "$commit" "$harness" > "$build/build.json"

export CARGO_TARGET_DIR=$build/target
cargo build --release --locked --manifest-path "$build/harness/Cargo.toml" "${features[@]}"
cargo build --release --locked --manifest-path "$build/source/Cargo.toml" -p constellation-cli
echo "$build/target/release/fault-schedule"
echo "$build/target/release/constellation"
