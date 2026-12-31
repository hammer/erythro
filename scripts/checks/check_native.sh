#!/usr/bin/env bash
# Exercise both native entry points without a Python environment or a JAX host.
set -euo pipefail

if [[ $# != 1 || -z $1 ]]; then
    echo "usage: $0 PJRT_DIR" >&2
    exit 2
fi
plugin=$(realpath -m -- "$1")
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$root"
blood check
blood lint
blood test
blood test --engine native
blood build erythro.main --release -o erythro
blood build rill.main --release -o rill/run
./rill/run plan rill/examples/trace.json
./scripts/pjrt/build_native.sh "$plugin"
./scripts/checks/check_pjrt_cache.sh "$plugin"
./scripts/checks/check_plugins.sh "$plugin"
./scripts/checks/check_core.sh "$plugin"
./scripts/checks/check_kernels.sh "$plugin"

# A child process has no interpreter, external compiler or library search path.
native() {
    env -i PATH=/nonexistent "$@"
}
native ./erythro pjrt-probe "$plugin/pjrt_cpu.so"
native ./erythro pjrt-derivative "$plugin/pjrt_cpu.so"
native ./erythro native-check "$plugin"
native ./erythro native "$plugin" \
    '{"compute":"fp32","donate":true,"audit":true,"model":{"variants":{"moe_experts":4,"moe_top_k":2}}}' \
    '{"steps":4,"seeds":[31,17]}'
native ./rill/run train "$plugin" rill/examples/moe.json
native ./rill/run train "$plugin" rill/examples/mesh.json
native ./rill/run compare "$plugin" benchmarks/balance/code.json

# Repeat an interrupted training trajectory with a cold and a warm cache.
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
train() {
    native ERYTHRO_PJRT_CACHE_DIR="$work/cache" "$root/rill/run" train "$plugin" \
        '{"training":{"compute":"fp32"},"trial":{"steps":5,"seeds":[17]},'"$1"'}'
}
train '"checkpoint":"full"' 2>cold.log || { cat cold.log >&2; exit 1; }
train '"checkpoint":"partial","stop_after":2'
train '"checkpoint":"resumed","resume":"partial"' 2>warm.log || { cat warm.log >&2; exit 1; }
grep -q 'PJRT cache stored' cold.log
grep -q 'PJRT cache hit' warm.log
cmp full resumed
echo "Native training and restart passed"
