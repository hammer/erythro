#!/usr/bin/env bash
# Rebuild one dependency of a fixed FFI handler, then try the old checkpoint.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 PJRT_DIR XLA_INCLUDE_DIR" >&2
    exit 2
fi
plugin=$(realpath -- "$1")
include=$(realpath -- "$2")
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"

# Expose only a forwarding function. The real embedding pullback lives in
# libtable.so. Its replacement deliberately drops gradients for every token.
compile=(g++ -std=c++17 -shared -fPIC -isystem "$include" -Wl,-z,defs)
"${compile[@]}" "$root/examples/kernels/embedding.cc" -o libtable.so
cp libtable.so original.so
"${compile[@]}" -x c++ - -L. -ltable -Wl,-rpath,'$ORIGIN' -o wrapper.so <<'CPP'
#include "xla/ffi/api/c_api.h"
extern "C" XLA_FFI_Error* hemax_embedding_vjp(XLA_FFI_CallFrame*);
extern "C" XLA_FFI_Error* dispatch(XLA_FFI_CallFrame* frame) {
  return hemax_embedding_vjp(frame);
}
CPP

runner=$root/rill/run
trial='{"steps":6,"seeds":[31],"data_seed":7}'
builtin='{"compute":"fp32","donate":true}'
ffi='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ffi":{"platform":"cpu","library":"./wrapper.so","handler":"dispatch","dependencies":["./libtable.so"]}}]}'
cp "$root/examples/kernels/embedding.mlir" .
stable='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"embedding.mlir"}]}'
native() {
    env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$work/cache" "$runner" "$@"
}
recipe() {
    printf '{"training":%s,"trial":%s,%s}' "$1" "$trial" "$2"
}
reject() {
    local reason=$1
    shift
    if native "$@" > unexpected 2>error; then
        echo "expected failure matching $reason" >&2
        exit 1
    fi
    grep -Fq -- "$reason" error || { cat error >&2; exit 1; }
}
compare() {
    local expected=$1
    local pair
    printf -v pair '{"baseline":%s,"candidate":%s,"trial":%s}' "$builtin" "$ffi" "$trial"
    native compare "$plugin" "$pair" --allow-ffi > pair
    grep -q "\"ties\":$expected" pair
}

# Use a new process for each run. Cacheable StableHLO resumes provide a
# positive control for the cache instrumentation. Times include process startup.
printf 'binding,run,wall_ms,trace_compile_ms\n'
train() {
    local label=$1 run=$2 model=$3 settings=$4
    local args=() start stop
    if [[ $label == ffi ]]; then args+=(--allow-ffi); fi
    start=$(date +%s%N)
    native train "$plugin" "$(recipe "$model" "$settings")" "${args[@]}" > report 2>log || { cat log >&2; exit 1; }
    stop=$(date +%s%N)
    if [[ $label == ffi ]]; then
        if grep -Eq 'PJRT cache (hit|stored)' log; then echo "unexpected FFI executable reuse" >&2; exit 1; fi
    elif [[ $run == resume* ]]; then
        grep -q 'PJRT cache hit' log
    fi
    local compile
    compile=$(sed -nE 's/.*"trace_compile_ns":([0-9]+).*/\1/p' report)
    [[ $compile =~ ^[0-9]+$ ]]
    printf '%s,%s,%s,%s\n' "$label" "$run" "$(((stop-start)/1000000))" "$((compile/1000000))"
}

partial='"checkpoint":"part","stop_after":3'
resume='"checkpoint":"resumed","resume":"part"'
trials=${CHECK_LINKER_TRIALS:-1}
reject --allow-ffi train "$plugin" "$(recipe "$ffi" "$partial")"
for label in stable ffi; do
    model=$stable
    if [[ $label == ffi ]]; then model=$ffi; fi
    train "$label" full "$model" '"checkpoint":"whole"'
    train "$label" partial "$model" "$partial"
    for trial_id in $(seq 1 "$trials"); do
        train "$label" "resume-$trial_id" "$model" "$resume"
        cmp whole resumed
    done
done

compare 1
native plan "$(recipe "$ffi" "$resume")" > before
# Demonstrate why the dependency must be declared.
untracked=$(printf '%s' "$ffi" | sed 's/,"dependencies":\["\.\/libtable.so"\]//')
native plan "$(recipe "$untracked" "$resume")" > untracked-before
sed 's/+= gradient\[col\]/+= 0.0f * gradient[col]/' "$root/examples/kernels/embedding.cc" > broken.cc
"${compile[@]}" broken.cc -o libtable.so
native plan "$(recipe "$untracked" "$resume")" > untracked-after
cmp untracked-before untracked-after
native plan "$(recipe "$ffi" "$resume")" > after
if cmp -s before after; then echo "unchanged fingerprint" >&2; exit 1; fi
reject 'incompatible checkpoint' train "$plugin" "$(recipe "$ffi" "$resume")" --allow-ffi
compare 0
mv libtable.so changed.so
reject 'cannot read FFI library or dependency' plan "$(recipe "$ffi" "$resume")"
cp original.so libtable.so
train ffi restored "$ffi" "$resume"
cmp whole resumed
echo "Dependent library rebuild and checkpoint checks passed" >&2
