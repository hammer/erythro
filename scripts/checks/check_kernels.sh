#!/usr/bin/env bash
# Pass an optional prebuilt example library for the typed CPU handler check.
set -euo pipefail
plugin=$(realpath -- "${1:?usage: check_kernels.sh PJRT_DIR [HANDLER_LIBRARY]}")
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
runner=$root/rill/run
if [[ $# == 2 ]]; then cp -- "$2" "$work/embedding.so"; fi

native() {
    env -i PATH=/nonexistent ERYTHRO_PJRT_CACHE_DIR="$work/cache" "$@"
}

reject() {
    local reason=$1
    shift
    if native "$@" >"$work/unexpected" 2>"$work/error"; then
        echo "expected failure matching $reason" >&2
        exit 1
    fi
    grep -Fq -- "$reason" "$work/error" || { cat "$work/error" >&2; exit 1; }
}

builtin='{"compute":"fp32","donate":true}'
trial='{"steps":6,"seeds":[31],"data_seed":7}'
pair() {
    printf '{"baseline":%s,"candidate":%s,"trial":%s}' "$1" "$2" "$trial"
}

if [[ $# == 2 ]]; then
    cd "$work"
    ffi='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ffi":{"platform":"cpu","library":"./embedding.so","handler":"erythro_embedding_vjp"}}]}'
    reject --allow-ffi "$runner" compare "$plugin" "$(pair "$builtin" "$ffi")"
    reject 'requires cuda' "$runner" compare "$plugin" "$(pair "$builtin" "${ffi/cpu/cuda}")" --allow-ffi
    native "$runner" compare "$plugin" "$(pair "$builtin" "$ffi")" --allow-ffi > handler
    grep -q '"ties":1' handler
    # Both arms use one PJRT client and register the same target.
    native "$runner" compare "$plugin" "$(pair "$ffi" "$ffi")" --allow-ffi > repeated
    grep -q '"ties":1' repeated
    echo "Kernel handler checks passed"
    exit 0
fi

cd "$root"
native "$runner" compare "$plugin" rill/examples/kernels.json > "$work/pair"
grep -q '"ties":2' "$work/pair"
bf16='{"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding_bf16.mlir"}]}'
native "$runner" compare "$plugin" "$(pair '{}' "$bf16")" > "$work/bfloat"
grep -q '"ties":1' "$work/bfloat"
# The caller owns the mesh. The BF16 private helper sees global input types.
axes='"axes":[{"name":"data","size":2}]'
helper='{"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding_helpers.mlir"}],'"$axes"'}'
native "$runner" compare "$plugin" "$(pair "{$axes}" "$helper")" > "$work/helper"
grep -q '"ties":1' "$work/helper"

# Keep the path and JSON constant while changing just the implementation.
cd "$work"
cp "$root/examples/kernels/embedding.mlir" gradient.mlir
linked='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"gradient.mlir"}]}'
train() {
    printf '{"training":%s,"trial":%s,%s}' "$linked" "$trial" "$1"
}
resume=$(train '"checkpoint":"resumed","resume":"part"')
native "$runner" train "$plugin" "$(train '"checkpoint":"whole"')" > /dev/null
native "$runner" train "$plugin" "$(train '"checkpoint":"part","stop_after":3')" > /dev/null
native "$runner" train "$plugin" "$resume" > /dev/null
cmp whole resumed
cp "$root/examples/kernels/zero.mlir" gradient.mlir
reject 'incompatible checkpoint' "$runner" train "$plugin" "$resume"
grep -q 'PJRT cache stored' "$work/error"
native "$runner" compare "$plugin" "$(pair "$builtin" "$linked")" > control
grep -q '"ties":0' control
sed 's/dense<0.0>/dense<0x7FC00000>/' "$root/examples/kernels/zero.mlir" > gradient.mlir
reject 'kernel @embedding_vjp' "$runner" train "$plugin" "$(train '"check_finite":true')"
echo "Kernel comparisons and checkpoint tests passed"
