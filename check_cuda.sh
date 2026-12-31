#!/usr/bin/env bash
# Check the driver and libraries without launching a PJRT GPU client.
set -euo pipefail

cd -- "$1"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

status=0
if [[ ${XLA_FLAGS:-} =~ (^|[[:space:]])--xla_gpu_cuda_data_dir=([^[:space:]]+) ]]; then
    toolkit=${BASH_REMATCH[2]}
else
    toolkit=/usr/local/cuda
fi
if [[ ! -r $toolkit/nvvm/libdevice/libdevice.10.bc ]]; then
    echo "Missing libdevice under $toolkit. Set XLA_FLAGS=--xla_gpu_cuda_data_dir=/path/to/cuda-13." >&2
    status=1
fi
if [[ ! -x $toolkit/bin/ptxas ]] && ! command -v ptxas >/dev/null; then
    echo "Missing ptxas. Put the CUDA 13 toolkit bin directory on PATH." >&2
    status=1
fi
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader ||
        echo "nvidia-smi failed. Check the NVIDIA driver and device mounts." >&2
fi

# CUDA dependencies are loaded lazily, so ldd on the plugin cannot see them.
# Use the actual loader search path and driver, without creating a PJRT client.
g++ -std=c++17 -x c++ - -ldl -o "$stage/probe" <<'CPP'
#include <cstdio>
#include <dlfcn.h>
#include <initializer_list>

int main() {
  int status = 0;
  for (auto lib : {"./liberythro_pjrt.so", "./pjrt_cuda.so", "libcudart.so.13",
                   "libcublas.so.13", "libcudnn.so.9", "libnccl.so.2"}) {
    if (!dlopen(lib, RTLD_NOW | RTLD_LOCAL)) {
      std::fprintf(stderr, "Cannot load %s: %s\n", lib, dlerror());
      status = 1;
    }
  }
  if (status)
    std::fprintf(stderr, "Check the installation and LD_LIBRARY_PATH for CUDA 13, cuDNN 9 and NCCL.\n");
  auto driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!driver) {
    std::fprintf(stderr, "Cannot load NVIDIA driver: %s. Check driver installation or container GPU access.\n", dlerror());
    return 1;
  }
  auto init = reinterpret_cast<int (*)(unsigned)>(dlsym(driver, "cuInit"));
  auto count = reinterpret_cast<int (*)(int*)>(dlsym(driver, "cuDeviceGetCount"));
  if (!init || !count) {
    std::fprintf(stderr, "Missing CUDA driver symbols. Check for stub libraries in LD_LIBRARY_PATH.\n");
    return 1;
  }
  int devices = 0;
  int error = init(0);
  if (!error) error = count(&devices);
  if (error || !devices) {
    std::fprintf(stderr, "No usable GPU (CUDA error %d). Check driver compatibility, /dev/nvidia* and CUDA_VISIBLE_DEVICES.\n", error);
    return 1;
  }
  std::printf("CUDA devices visible to the driver: %d\n", devices);
  return status;
}
CPP
"$stage/probe" || status=1
exit "$status"
