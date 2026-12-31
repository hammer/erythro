#!/usr/bin/env bash
# Optional Linux x86-64 PJRT plugin for a host with a CUDA 13 toolkit and cuDNN.
# Install next to the native CPU adapter. Only the shared object is loaded.
set -euo pipefail

if [[ $# != 1 || -z $1 || $(uname -sm) != 'Linux x86_64' ]]; then
    echo "usage: $0 DIR (Linux x86-64)" >&2
    exit 2
fi
cd -- "$1"
if [[ ! -f liberythro_pjrt.so ]]; then
    echo "Run ./build_native.sh DIR before installing CUDA support" >&2
    exit 1
fi
stage=$(mktemp -d .pjrt-cuda.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT

# This wheel provides PJRT 0.122. The CPU header requires at least 0.117.
wheel=jax_cuda13_pjrt-0.12.2-py3-none-manylinux_2_27_x86_64.whl
base=https://files.pythonhosted.org/packages/75/20/c781872a206a9dc77cd08e2815a51108462c9c87a31a21e6f16f63395905
checksum=dccd21849a3cf26779f8b5077fb42e08213fcd846191e349da3ce400de18dc1a
plugin=xla_cuda_plugin-0.12.2.so

if [[ ! -e "$wheel" ]]; then
    curl -fsSL --proto '=https' --retry 3 "$base/$wheel" -o "$stage/$wheel"
    (cd "$stage" && echo "$checksum  $wheel" | sha256sum --check --status)
    mv -fT -- "$stage/$wheel" "$wheel"
fi
echo "$checksum  $wheel" | sha256sum --check -
unzip -p "$wheel" jax_plugins/xla_cuda13/xla_cuda_plugin.so > "$stage/$plugin"
test -s "$stage/$plugin"
ln -s -- "$plugin" "$stage/pjrt_cuda.so"
mv -fT -- "$stage/$plugin" "$plugin"
mv -fT -- "$stage/pjrt_cuda.so" pjrt_cuda.so
