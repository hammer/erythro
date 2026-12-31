#!/usr/bin/env bash
# Stage on any Linux x86-64 host. Run --check on the actual GPU host.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$root/pjrt_cache.sh"
source "$root/cuda_runtime.sh"

action=install
case ${1:-} in
    --check|--with-runtime) action=$1; shift ;;
esac
if [[ $# != 1 || -z $1 || $(uname -sm) != 'Linux x86_64' ]]; then
    echo "usage: $0 [--check|--with-runtime] DIR (Linux x86-64)" >&2
    exit 2
fi
cd -- "$1"
if [[ ! -f liberythro_pjrt.so ]]; then
    echo "Run ./build_native.sh DIR before installing CUDA support" >&2
    exit 1
fi

# This wheel provides PJRT 0.122. The CPU header requires at least 0.117.
wheel=jax_cuda13_pjrt-0.12.2-py3-none-manylinux_2_27_x86_64.whl
base=https://files.pythonhosted.org/packages/75/20/c781872a206a9dc77cd08e2815a51108462c9c87a31a21e6f16f63395905
checksum=dccd21849a3cf26779f8b5077fb42e08213fcd846191e349da3ce400de18dc1a
plugin=xla_cuda_plugin-0.12.2.so
payload=jax_plugins/xla_cuda13/xla_cuda_plugin.so

if [[ $action == --check ]]; then
    if [[ ! -f "$wheel" || ! -f pjrt_cuda.so ]]; then
        echo "Missing CUDA plugin or wheel. Run ./install_cuda.sh DIR first." >&2
        exit 1
    fi
    verify_pjrt_file "$wheel" "$checksum"
    if ! unzip -p "$wheel" "$payload" | cmp -s - pjrt_cuda.so; then
        echo "CUDA plugin differs from the pinned wheel. Rerun ./install_cuda.sh DIR." >&2
        exit 1
    fi
    if [[ -d cuda-runtime ]]; then
        (cd cuda-runtime && sha256sum --quiet -c SHA256SUMS)
    fi
    activate_cuda_runtime .
    "$root/check_cuda.sh" .
    exit
fi

if [[ $action == --with-runtime ]]; then check_cuda_path "$(pwd -P)"; fi
stage_pjrt_install
fetch_pjrt_file "$wheel" "$checksum" "$base/$wheel"
unzip -p "$wheel" "$payload" > "$stage/$plugin"
test -s "$stage/$plugin"
if [[ $action == --with-runtime ]]; then
    install_cuda_runtime "$root/cuda13.lock"
fi
ln -s -- "$plugin" "$stage/pjrt_cuda.so"
mv -fT -- "$stage/$plugin" "$plugin"
mv -fT -- "$stage/pjrt_cuda.so" pjrt_cuda.so
