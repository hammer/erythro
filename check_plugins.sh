#!/usr/bin/env bash
# Offline integration with the real CPU plugin, adapter and Rill executable.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: $0 DIR (from ./build_native.sh)" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source_dir=$(cd -- "$1" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/bin"
ln -s "$(type -P false)" "$work/bin/curl"
export PATH="$work/bin:$PATH"
cp -- "$source_dir/liberythro_pjrt.so" "$work/"
plugin=$source_dir/pjrt_cpu.so
sha=$(sha256sum < "$plugin")
recipe='{"trial":{"steps":1,"seeds":[31]}}'

expect_failure() {
    local reason=$1
    shift
    if "$@" > "$work/log" 2>&1; then
        echo "Unexpected success. Expected $reason" >&2
        exit 1
    fi
    grep -Fq -- "$reason" "$work/log" || { cat "$work/log" >&2; exit 1; }
}

"$root/pjrt.sh" install "$work" cpu "$plugin" "${sha%% *}"
# Neither a corrupt input nor a shared library without the API can displace it.
other="$work/liberythro_pjrt.so"
expect_failure "Unexpected SHA256" "$root/pjrt.sh" install "$work" cpu "$other" "${sha%% *}"
sha=$(sha256sum < "$other")
expect_failure "GetPjrtApi" "$root/pjrt.sh" install "$work" cpu "$other" "${sha%% *}"
cmp -- "$plugin" "$work/pjrt_cpu.so"
expect_failure "Missing cuda plugin" "$root/pjrt.sh" run "$work" cuda train "$recipe"

# A hidden GPU must leave auto selection on the real CPU trainer.
ln -s pjrt_cpu.so "$work/pjrt_cuda.so"
export CUDA_VISIBLE_DEVICES=''
"$root/pjrt.sh" list "$work" > "$work/plugins"
grep -q $'^cuda\tunavailable\t' "$work/plugins"
grep -q $'^cpu\tvisible\t' "$work/plugins"
"$root/pjrt.sh" run "$work" auto train "$recipe" > "$work/trial"
grep -q '"step":1' "$work/trial"

# A mislabeled plugin must fail both entry points instead of running on CPU.
for backend in cuda rocm tpu; do
    if [[ $backend != cuda ]]; then ln -s pjrt_cpu.so "$work/pjrt_$backend.so"; fi
    expect_failure "expected $backend PJRT, got cpu" "$root/pjrt.sh" run "$work" "$backend" train "$recipe"
    expect_failure "expected $backend PJRT, got cpu" "$root/pjrt.sh" run "$work" "$backend" compare "$root/rill/examples/compare.json"
done

# Refuse unrepresentable paths before staging several gigabytes.
mkdir "$work/bad path"
ln -s ../liberythro_pjrt.so "$work/bad path/liberythro_pjrt.so"
expect_failure "whitespace or colons" "$root/install_cuda.sh" --with-runtime "$work/bad path"

# If available, also test bundled CUDA. A corrupt wheel must fail locally
# before publication, while a valid installation can find its own toolchain.
if compgen -G "$source_dir/jax_cuda13_pjrt-*.whl" >/dev/null; then
    ln -s "$source_dir"/jax_cuda13_pjrt-*.whl "$work/"
    first=$(awk '!/^#/ && NF {print $2; exit}' "$root/cuda13.lock")
    echo damaged > "$work/${first##*/}"
    expect_failure "Unexpected SHA256" "$root/install_cuda.sh" --with-runtime "$work"
    test ! -e "$work/cuda-runtime"
    cmp "$work/pjrt_cuda.so" "$plugin"
fi
if [[ -d $source_dir/cuda-runtime ]]; then
    source "$root/cuda_runtime.sh"
    (
        unset XLA_FLAGS
        activate_cuda_runtime "$source_dir"
        ptxas --version | grep 'release 13\.'
        test -s "${XLA_FLAGS#--xla_gpu_cuda_data_dir=}/nvvm/libdevice/libdevice.10.bc"
        test -s "${LD_LIBRARY_PATH%%:*}/libcudart.so.13"
    )
    XLA_FLAGS=--xla_gpu_cuda_data_dir=/other expect_failure "Remove --xla_gpu_cuda_data_dir" \
        "$root/pjrt.sh" run "$source_dir" cuda train "$recipe"
fi
echo "PJRT plugin checks passed"
