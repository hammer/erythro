#!/usr/bin/env bash
# Both runtime bindings use the C header from the CPU plugin's exact XLA revision.
set -euo pipefail

revision=571b44e57674194ab441648fa3feb3f43e43ef2a
release=v0.117.2
header=pjrt_c_api.h
header_sha=7aa9201370e18f9316e5b6a3745ef5abe07bc467929899aefdddb7511a1f6d5c
archive=pjrt_cpu_linux_amd64.tar.gz
archive_sha=5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a
library=pjrt_c_api_cpu_${release}_plugin.so

verify() {
    local digest
    digest=$(sha256sum < "$1")
    if [[ ${digest%% *} != "$2" ]]; then
        echo "unexpected SHA256 for $1" >&2
        exit 1
    fi
}

fetch() {
    local file=$1 checksum=$2 url=$3
    if [[ -e "$file" ]]; then
        verify "$file" "$checksum"
        return
    fi
    curl -fsSL --retry 3 --proto '=https' "$url" -o "$stage/$file"
    verify "$stage/$file" "$checksum"
    mv -fT -- "$stage/$file" "$file"
}

if [[ $# != 2 || -z $2 ]]; then
    echo "usage: $0 (--check-header|--cpu) DIR" >&2
    exit 2
fi
if [[ $1 == --check-header ]]; then
    verify "$2/$header" "$header_sha"
    exit
fi
if [[ $1 != --cpu || $(uname -sm) != 'Linux x86_64' ]]; then
    echo "expected --cpu on Linux x86-64" >&2
    exit 2
fi

mkdir -p -- "$2"
cd -- "$2"
stage=$(mktemp -d .pjrt-install.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
fetch "$header" "$header_sha" "https://raw.githubusercontent.com/openxla/xla/$revision/xla/pjrt/c/$header"
fetch "$archive" "$archive_sha" "https://github.com/gomlx/pjrt-cpu-binaries/releases/download/$release/$archive"
# Stream just the named payload. Never unpack arbitrary archive paths into DIR.
tar -xOzf "$archive" "$library" > "$stage/$library"
test -s "$stage/$library"
mv -fT -- "$stage/$library" "$library"
printf '%s/%s\n' "$(pwd -P)" "$library"
