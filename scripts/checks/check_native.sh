#!/usr/bin/env bash
# Exercise the native entry point without a Python environment or a JAX host.
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
    echo "usage: $0 PJRT_DIR" >&2
    exit 2
fi
plugin=$(realpath -m -- "$1")
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

# Download/verify the CPU plugin concurrently with Blood checks and release builds.
./scripts/pjrt/build_native.sh "$plugin" >"$work/pjrt.log" 2>&1 &
pjrt_pid=$!

blood check
blood lint
blood test
blood test --engine native
blood build hemax.main --release -o hemax
./hemax plan examples/recipes/trace.json
env -i PATH=/nonexistent ./hemax emit ptx sm_80 all >/dev/null
env -i PATH=/nonexistent ./hemax emit ptx sm_90 gate >/dev/null
if ! wait "$pjrt_pid"; then
    cat "$work/pjrt.log" >&2
    exit 1
fi

# A child process has no interpreter, external compiler or library search path.
native() {
    env -i PATH=/nonexistent "$@"
}

shared_cache="$work/shared-cache"
mkdir -m 700 "$shared_cache"
pids=()
logs=()
launch() {
    local name=$1
    shift
    local log="$work/$name.log"
    logs+=("$log")
    ( "$@" ) >"$log" 2>&1 &
    pids+=($!)
}

launch installer bash -euo pipefail -c '
    cd "$1"
    ./scripts/checks/check_pjrt_cache.sh "$2"
    ./scripts/checks/check_plugins.sh "$2"
    ./scripts/checks/check_core.sh "$2"
' _ "$root" "$plugin"

launch kernels ./scripts/checks/check_kernels.sh "$plugin"

launch training bash -euo pipefail -c '
    cd "$1"
    plugin=$2
    cache=$3
    native() { env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$cache" "$@"; }
    native ./hemax probe pjrt-probe "$plugin/pjrt_cpu.so"
    native ./hemax probe pjrt-derivative "$plugin/pjrt_cpu.so"
    native ./hemax probe native-check "$plugin"
    native ./hemax probe native "$plugin" \
        '\''{"compute":"fp32","donate":true,"audit":true,"model":{"variants":{"moe_experts":4,"moe_top_k":2}}}'\'' \
        '\''{"steps":4,"seeds":[31,17]}'\''
    native ./hemax train "$plugin" examples/recipes/moe.json
    native ./hemax train "$plugin" examples/recipes/mesh.json
    native ./hemax compare "$plugin" benchmarks/balance/code.json
' _ "$root" "$plugin" "$shared_cache"

# Repeat an interrupted training trajectory with a fresh cold and warm cache.
launch restart bash -euo pipefail -c '
    root=$1 plugin=$2 dir=$3
    mkdir -p "$dir"
    cd "$dir"
    train() {
        env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$dir/cache" "$root/hemax" train "$plugin" \
            '\''{"training":{"compute":"fp32"},"trial":{"steps":5,"seeds":[17]},'\''"$1"'\''}'\''
    }
    train '\''"checkpoint":"full"'\'' 2>cold.log || { cat cold.log >&2; exit 1; }
    train '\''"checkpoint":"partial","stop_after":2'\''
    train '\''"checkpoint":"resumed","resume":"partial"'\'' 2>warm.log || { cat warm.log >&2; exit 1; }
    grep -q '\''PJRT cache stored'\'' cold.log
    grep -q '\''PJRT cache hit'\'' warm.log
    cmp full resumed
' _ "$root" "$plugin" "$work/restart"

failed=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        cat "${logs[$i]}" >&2
        failed=1
    fi
done
if (( failed )); then
    exit 1
fi
echo "Native training and restart passed"
