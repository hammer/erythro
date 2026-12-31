#!/usr/bin/env bash
# Install the CPU plugin. Blood opens it directly through the PJRT C API.
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
    echo "usage: $0 DIR" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
exec "$root/pjrt_artifacts.sh" --cpu "$1" >/dev/null
