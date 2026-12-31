#!/usr/bin/env bash
# Offline integration with the real CPU plugin and Hemax executable.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: $0 DIR (from ./scripts/pjrt/build_native.sh)" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "$0")/../.." && pwd -P)
source_dir=$(cd -- "$1" && pwd -P)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/bin"
ln -s "$(type -P false)" "$work/bin/curl"
export PATH="$work/bin:$PATH"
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

"$root/scripts/pjrt/pjrt.sh" install "$work" cpu "$plugin" "${sha%% *}"
# Native hemax doctor runs with no Python or PATH and checks plugins, cache, and transfer env.
env -i PATH=/nonexistent "$root/hemax" doctor "$work" --json > "$work/doctor.json"
grep -Fq '"ok":true' "$work/doctor.json"
grep -Fq '"backend":"cpu"' "$work/doctor.json"
grep -Fq '"usable":true' "$work/doctor.json"
grep -Fq '"abi_major":0' "$work/doctor.json"
env -i PATH=/nonexistent "$root/hemax" doctor "$work/missing" --json > "$work/doctor_missing.json"
grep -Fq '"ok":false' "$work/doctor_missing.json"
grep -Fq '"pjrt_dir_exists":false' "$work/doctor_missing.json"
mkdir -m 700 "$work/cache_ok"
env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$work/cache_ok" "$root/hemax" doctor "$work" --json > "$work/doctor_cache_ok.json"
grep -Fq '"ok":true' "$work/doctor_cache_ok.json"
grep -Fq '"mode_octal":"0700"' "$work/doctor_cache_ok.json"
mkdir -m 755 "$work/cache_open"
env -i PATH=/nonexistent HEMAX_PJRT_CACHE_DIR="$work/cache_open" "$root/hemax" doctor "$work" --json > "$work/doctor_cache_open.json"
grep -Fq '"ok":false' "$work/doctor_cache_open.json"
grep -Fq '"private_ok":false' "$work/doctor_cache_open.json"
env -i PATH=/nonexistent HEMAX_PJRT_TRANSFER=bogus "$root/hemax" doctor "$work" --json > "$work/doctor_transfer.json"
grep -Fq '"ok":false' "$work/doctor_transfer.json"
grep -Fq 'HEMAX_PJRT_TRANSFER must be pinned or copy' "$work/doctor_transfer.json"
# Both a corrupt input and a non-plugin ELF file must leave the installation intact.
other=$(type -P true)
expect_failure "Unexpected SHA256" "$root/scripts/pjrt/pjrt.sh" install "$work" cpu "$other" "${sha%% *}"
sha=$(sha256sum < "$other")
expect_failure "GetPjrtApi" "$root/scripts/pjrt/pjrt.sh" install "$work" cpu "$other" "${sha%% *}"
cmp -- "$plugin" "$work/pjrt_cpu.so"
expect_failure "Missing cuda plugin" "$root/scripts/pjrt/pjrt.sh" run "$work" cuda train "$recipe"

# A hidden GPU must leave auto selection on the real CPU trainer.
ln -s pjrt_cpu.so "$work/pjrt_cuda.so"
export CUDA_VISIBLE_DEVICES=''
"$root/scripts/pjrt/pjrt.sh" list "$work" > "$work/plugins"
grep -q $'^cuda\tunavailable\t' "$work/plugins"
grep -q $'^cpu\tvisible\t' "$work/plugins"
"$root/scripts/pjrt/pjrt.sh" run "$work" auto train "$recipe" > "$work/trial"
grep -q '"step":1' "$work/trial"

# A mislabeled plugin must fail both entry points instead of running on CPU.
for backend in cuda rocm tpu; do
    if [[ $backend != cuda ]]; then ln -s pjrt_cpu.so "$work/pjrt_$backend.so"; fi
    expect_failure "expected $backend PJRT, got cpu" "$root/scripts/pjrt/pjrt.sh" run "$work" "$backend" train "$recipe"
    expect_failure "expected $backend PJRT, got cpu" "$root/scripts/pjrt/pjrt.sh" run "$work" "$backend" compare "$root/examples/recipes/compare.json"
done

# Refuse unrepresentable paths before staging several gigabytes.
mkdir "$work/bad path"
expect_failure "whitespace or colons" "$root/scripts/pjrt/install_cuda.sh" --with-runtime "$work/bad path"

# If available, also test bundled CUDA. A corrupt wheel must fail locally
# before publication, while a valid installation can find its own toolchain.
if compgen -G "$source_dir/jax_cuda13_pjrt-*.whl" >/dev/null; then
    ln -s "$source_dir"/jax_cuda13_pjrt-*.whl "$work/"
    first=$(awk '!/^#/ && NF {print $2; exit}' "$root/scripts/pjrt/cuda13.lock")
    echo damaged > "$work/${first##*/}"
    expect_failure "Unexpected SHA256" "$root/scripts/pjrt/install_cuda.sh" --with-runtime "$work"
    test ! -e "$work/cuda-runtime"
    cmp "$work/pjrt_cuda.so" "$plugin"
fi
if [[ -d $source_dir/cuda-runtime ]]; then
    source "$root/scripts/pjrt/cuda_runtime.sh"
    (
        unset XLA_FLAGS
        activate_cuda_runtime "$source_dir"
        ptxas --version | grep 'release 13\.'
        test -s "${XLA_FLAGS#--xla_gpu_cuda_data_dir=}/nvvm/libdevice/libdevice.10.bc"
        test -s "${LD_LIBRARY_PATH%%:*}/libcudart.so.13"
    )
    XLA_FLAGS=--xla_gpu_cuda_data_dir=/other expect_failure "Remove --xla_gpu_cuda_data_dir" \
        "$root/scripts/pjrt/pjrt.sh" run "$source_dir" cuda train "$recipe"
fi
echo "PJRT plugin checks passed"
