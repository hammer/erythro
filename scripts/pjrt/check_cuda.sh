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

# CUDA dependencies load lazily. Probe the actual loader and driver without
# creating a PJRT client or reserving accelerator memory.
git init -q "$stage"
cat > "$stage/package.blood" <<'BLOOD'
Package {
    name: "cuda_check"
    entry: "cuda_check.main"
    ffi: Ffi { symbols: ["dlopen", "dlsym", "@indirect"], linux: Link { libs: ["dl"] } }
}
BLOOD
cat > "$stage/main.blood" <<'BLOOD'
namespace cuda_check

extern service Driver {
    fn load(name: std.ffi.CStr, flags: i32) -> u64 = "dlopen"
    fn symbol(lib: u64, name: std.ffi.CStr) -> u64 = "dlsym"
    @indirect fn init(fp: u64, flags: u32) -> i32
    @indirect fn count(fp: u64, mut devices: i32) -> i32
}

pub fn main() -> u8 needs { std.sys.Stdio } fails { std.Malformed } {
    provide { std.Unsafe, Driver } {
        let status = 0u8
        for name in [c"./pjrt_cuda.so", c"libcudart.so.13", c"libcublas.so.13", c"libcudnn.so.9", c"libnccl.so.2"] {
            if Driver.load(name, 2) == 0 {
                let path = name.to_str()?
                std.sys.Stdio.eprintln("Cannot load $path")
                status = 1
            }
        }
        if status != 0 {
            std.sys.Stdio.eprintln("Check the installation and LD_LIBRARY_PATH for CUDA 13, cuDNN 9 and NCCL.")
        }
        let driver = Driver.load(c"libcuda.so.1", 2)
        if driver == 0 {
            std.sys.Stdio.eprintln("Cannot load NVIDIA driver libcuda.so.1. Check driver installation or container GPU access.")
            return 1
        }
        let init = Driver.symbol(driver, c"cuInit")
        let count = Driver.symbol(driver, c"cuDeviceGetCount")
        if init == 0 || count == 0 {
            std.sys.Stdio.eprintln("Missing CUDA driver symbols. Check for stub libraries in LD_LIBRARY_PATH.")
            return 1
        }
        let devices = 0i32
        let error = Driver.init(init, 0)
        if error == 0 { error = Driver.count(count, mut devices) }
        if error != 0 || devices < 1 {
            std.sys.Stdio.eprintln("No usable GPU (CUDA error $error). Check driver compatibility, /dev/nvidia* and CUDA_VISIBLE_DEVICES.")
            return 1
        }
        std.sys.Stdio.eprintln("CUDA devices visible to the driver: $devices")
        status
    }
}
BLOOD
(cd "$stage" && blood build --release --offline -o probe)
"$stage/probe" || status=1
exit "$status"
