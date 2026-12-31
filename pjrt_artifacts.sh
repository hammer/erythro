#!/usr/bin/env bash
# Both runtime bindings use the C header from the CPU plugin's exact XLA revision.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$root/pjrt_cache.sh"

revision=571b44e57674194ab441648fa3feb3f43e43ef2a
release=v0.117.2
header=pjrt_c_api.h
header_sha=7aa9201370e18f9316e5b6a3745ef5abe07bc467929899aefdddb7511a1f6d5c
archive=pjrt_cpu_linux_amd64.tar.gz
archive_sha=5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a
library=pjrt_c_api_cpu_${release}_plugin.so

if [[ $# != 2 || -z $2 ]]; then
    echo "usage: $0 (--check-header|--cpu) DIR" >&2
    exit 2
fi
if [[ $1 == --check-header ]]; then
    verify_pjrt_file "$2/$header" "$header_sha"
    exit
fi
if [[ $1 != --cpu || $(uname -sm) != 'Linux x86_64' ]]; then
    echo "expected --cpu on Linux x86-64" >&2
    exit 2
fi

mkdir -p -- "$2"
cd -- "$2"
stage_pjrt_install
fetch_pjrt_file "$header" "$header_sha" "https://raw.githubusercontent.com/openxla/xla/$revision/xla/pjrt/c/$header"
fetch_pjrt_file "$archive" "$archive_sha" "https://github.com/gomlx/pjrt-cpu-binaries/releases/download/$release/$archive"
# Stream just the named payload. Never unpack arbitrary archive paths into DIR.
tar -xOzf "$archive" "$library" > "$stage/$library"
test -s "$stage/$library"
mv -fT -- "$stage/$library" "$library"
printf '%s/%s\n' "$(pwd -P)" "$library"
