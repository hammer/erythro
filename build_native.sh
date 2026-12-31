#!/usr/bin/env bash
# Build the shared library loaded by Blood. No Python interpreter is needed.
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
    echo "usage: $0 DIR" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
library=$("$root/pjrt_artifacts.sh" --cpu "$1")
directory=$(dirname -- "$library")
stage=$(mktemp -d -- "$directory/.pjrt-build.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

clang++ --gcc-install-dir="$(dirname -- "$(g++ -print-libgcc-file-name)")" \
    -O2 -std=c++17 -shared -fPIC -I "$directory" \
    "$root/pjrt_blood.cc" -ldl -lcrypto -o "$stage/liberythro_pjrt.so"
ln -s -- "$(basename -- "$library")" "$stage/pjrt_cpu.so"
mv -fT -- "$stage/pjrt_cpu.so" "$directory/pjrt_cpu.so"
mv -fT -- "$stage/liberythro_pjrt.so" "$directory/liberythro_pjrt.so"
