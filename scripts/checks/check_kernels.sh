#!/usr/bin/env bash
# Pass an optional prebuilt example library for the typed CPU handler check, or
# --check-spills XLA_INCLUDE_DIR [TARGET...] to compile CUDA kernels with ptxas spill checks.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)

if [[ ${1:-} == "--check-spills" ]]; then
    shift
    if [[ ${1:-} == "--parse-log" ]]; then
        exec python3 "$root/scripts/checks/check_cuda_spills.py" --check-spills "$@"
    fi
    if [[ ${1:-} == "--ptx" ]]; then
        shift
        args=(--check-spills)
        saw_suite=0
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --arch|--ptxas|--hemax|--ptx-file)
                    args+=("$1" "${2:?missing value for $1}")
                    if [[ $1 == "--ptx-file" ]]; then saw_suite=1; fi
                    shift 2
                    ;;
                --json)
                    args+=("$1")
                    shift
                    ;;
                *)
                    args+=(--ptx-suite "$1")
                    saw_suite=1
                    shift
                    ;;
            esac
        done
        if (( ! saw_suite )); then
            args+=(--ptx-suite all)
        fi
        exec python3 "$root/scripts/checks/check_cuda_spills.py" "${args[@]}"
    fi
    include=${1:?usage: check_kernels.sh --check-spills XLA_INCLUDE_DIR [experts|embedding|ffi-gate|all] [--arch sm_90]}
    shift
    args=(--check-spills --include "$include")
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --arch|--nvcc|--extra-flag|--output|--source)
                args+=("$1" "${2:?missing value for $1}")
                shift 2
                ;;
            --json)
                args+=("$1")
                shift
                ;;
            *)
                args+=(--target "$1")
                shift
                ;;
        esac
    done
    exec python3 "$root/scripts/checks/check_cuda_spills.py" "${args[@]}"
fi

plugin=$(realpath -- "${1:?usage: check_kernels.sh PJRT_DIR [HANDLER_LIBRARY] or check_kernels.sh --check-spills XLA_INCLUDE_DIR [TARGET...]}")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
runner=$root/hemax
if [[ $# == 2 ]]; then cp -- "$2" "$work/embedding.so"; fi

native() {
    env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$work/cache" "$@"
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
    ffi='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ffi":{"platform":"cpu","library":"./embedding.so","handler":"hemax_embedding_vjp"}}]}'
    reject --allow-ffi "$runner" compare "$plugin" "$(pair "$builtin" "$ffi")"
    reject 'requires cuda' "$runner" compare "$plugin" "$(pair "$builtin" "${ffi/cpu/cuda}")" --allow-ffi
    native "$runner" compare "$plugin" "$(pair "$builtin" "$ffi")" --allow-ffi > handler 2>handler.err &
    p1=$!
    # Both arms use one PJRT client and register the same target.
    native "$runner" compare "$plugin" "$(pair "$ffi" "$ffi")" --allow-ffi > repeated 2>repeated.err &
    p2=$!
    failed=0
    if ! wait "$p1"; then cat handler.err >&2; failed=1; fi
    if ! wait "$p2"; then cat repeated.err >&2; failed=1; fi
    if (( failed )); then exit 1; fi
    grep -q '"ties":1' handler
    grep -q '"ties":1' repeated
    echo "Kernel handler checks passed"
    exit 0
fi

cd "$root"
bf16='{"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding_bf16.mlir"}]}'
# The caller owns the mesh. The BF16 private helper sees global input types.
axes='"axes":[{"name":"data","size":2}]'
helper='{"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding_helpers.mlir"}],'"$axes"'}'

native "$runner" compare "$plugin" "$(pair '{}' "$bf16")" > "$work/bfloat" 2>"$work/bfloat.err" &
bf16_pid=$!
native "$runner" compare "$plugin" "$(pair "{$axes}" "$helper")" > "$work/helper" 2>"$work/helper.err" &
helper_pid=$!

native "$runner" compare "$plugin" examples/recipes/kernels.json > "$work/pair"
grep -q '"ties":2' "$work/pair"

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

# Verify Blood-PTX binding guardrails on CPU: built-ins skip --allow-ffi and
# reject cleanly on CPU; custom file/source bindings require --allow-ffi.
ptx_builtin='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ptx":{"builtin":"embedding_vjp"}}]}'
reject 'requires cuda' "$runner" compare "$plugin" "$(pair "$builtin" "$ptx_builtin")"
printf '.version 8.0\n.target sm_80\n.address_size 64\n.visible .entry noop() { ret; }\n' > "$work/custom.ptx"
ptx_custom='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ptx":{"file":"'"$work/custom.ptx"'","entry":"noop","block":32,"grid":{"kind":"fixed","divisor":1},"params":[{"kind":"ret_ptr","index":0}]}}]}'
reject --allow-ffi "$runner" compare "$plugin" "$(pair "$builtin" "$ptx_custom")"
reject 'requires cuda' "$runner" compare "$plugin" "$(pair "$builtin" "$ptx_custom")" --allow-ffi

failed=0
if ! wait "$bf16_pid"; then cat "$work/bfloat.err" >&2; failed=1; fi
if ! wait "$helper_pid"; then cat "$work/helper.err" >&2; failed=1; fi
if (( failed )); then exit 1; fi
grep -q '"ties":1' "$work/bfloat"
grep -q '"ties":1' "$work/helper"
echo "Kernel comparisons and checkpoint tests passed"
