# Choose a PJRT backend for Hemax

Use one `hemax` binary with a trusted directory of PJRT plugins. The launcher discovers installed plugins and selects a backend before starting a trial. It never downloads anything during a run. The setup uses native binaries from release archives and wheels, so you can run it without Python, pip or JAX.

## Start on CPU

On Linux x86-64, install the [native build prerequisites](PJRT.md#build-and-run-on-linux-x86-64). Add `unzip` for wheels, `readelf` from binutils for plugin inspection and `cmp` from diffutils for installation checks. From the repository root run

```sh
blood build hemax.main --release -o hemax
./scripts/pjrt/pjrt.sh install .pjrt cpu
./hemax doctor .pjrt --json
./scripts/pjrt/pjrt.sh list .pjrt
./scripts/pjrt/pjrt.sh run .pjrt auto train examples/recipes/moe.json
./scripts/pjrt/pjrt.sh run .pjrt cpu compare examples/recipes/compare.json
```

The CPU install runs `./scripts/pjrt/build_native.sh .pjrt`. It checks the CPU archive digest and publishes `pjrt_cpu.so`. Blood loads the plugin directly. You can install any backend in an empty directory, with no C++ compilation or header download. Only developers regenerating the bindings need `./scripts/pjrt/pjrt_artifacts.sh --header .pjrt`.

`hemax doctor [PJRT_DIR] [--json]` runs natively in Blood with no Python dependency and without compiling or running any graph. It inspects `cpu`, `cuda`, `rocm` and `tpu` plugins in `PJRT_DIR` (default `.pjrt`), reports PJRT ABI major/minor versions, FFI and DMA support, platforms, visible device counts and device kinds, and validates `HEMAX_PJRT_CACHE_DIR` permissions/writability and `HEMAX_PJRT_TRANSFER` mode.

`list` reports plugins, visibility hints and paths. It checks device files, visibility variables and, for NVIDIA, optionally `nvidia-smi`. It does not open a PJRT client. `auto` prefers one visible accelerator backend and otherwise chooses CPU. If multiple accelerator backends look available, choose one explicitly. For scheduled jobs, name the backend so missing devices fail the job. Once selected, a backend failure stops the trial.

The launcher writes the selection to stderr and leaves stdout for Hemax's JSON. Pass a recipe path or inline JSON as the last argument. Expose exactly as many accelerator devices as the recipe has [local partitions](TRAINING.md#data-fsdp-and-2d-expert-meshes). The example uses one.

## NVIDIA

If the machine already has a compatible CUDA 13 toolkit, cuDNN 9 and NCCL, run `./scripts/pjrt/pjrt.sh install .pjrt cuda`. To install the user-space libraries locally instead, review [NVIDIA's terms](https://docs.nvidia.com/cuda/eula/) and use

```sh
./scripts/pjrt/install_cuda.sh --with-runtime .pjrt
export CUDA_VISIBLE_DEVICES=0
./scripts/pjrt/install_cuda.sh --check .pjrt
./scripts/pjrt/pjrt.sh run .pjrt cuda train examples/recipes/moe.json
```

Keep at least 8 GB free for a fresh install and its download cache. The [CUDA lockfile](../scripts/pjrt/cuda13.lock) pins the Linux x86-64 wheels and SHA-256 digests for the [CUDA 13 plugin dependencies](https://pypi.org/pypi/jax-cuda13-plugin/0.12.2/json). The installer preserves the wheel layout and license notices. It stages a versioned directory and switches the `cuda-runtime` link after extraction and checks. Previous versions remain available to running jobs.

The launcher and `--check` set `PATH`, `LD_LIBRARY_PATH` and the XLA CUDA data directory for their own processes. Use an installation path without spaces or colons and remove any existing `--xla_gpu_cuda_data_dir` from `XLA_FLAGS`. Direct invocations of `./hemax` use your shell's environment. To return to system CUDA, unlink only the `.pjrt/cuda-runtime` symlink.

The host still needs a [compatible NVIDIA driver and GPU](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu). Staging works on a CPU host. Run `--check` on the GPU host to verify the pinned plugin, bundled files, loader paths and driver access. It uses Git and Blood to build a temporary driver probe offline. The probe calls `cuInit` and `cuDeviceGetCount` without opening a PJRT client. With an NVIDIA driver present, you can also run standalone pure-Blood PTX kernels (`./hemax probe ptx-cuda`) or zero-`nvcc` XLA FFI PTX kernels (`./hemax probe native-ptx-cuda .pjrt`); see [PTX kernels](PTX.md).

## AMD and TPU

These are experimental single-host paths. The pins follow [JAX 0.12.2's platform packages](https://pypi.org/pypi/jax/0.12.2/json). The installer extracts the native library without invoking any Python package code.

| Backend | Install command | Host requirements |
| --- | --- | --- |
| AMD | `./scripts/pjrt/pjrt.sh install .pjrt rocm` | [ROCm 7 PJRT](https://pypi.org/project/jax-rocm7-pjrt/0.12.2/) needs compatible ROCm libraries, including RCCL, MIOpen and the profiler SDK, on the loader path. |
| TPU | `./scripts/pjrt/pjrt.sh install .pjrt tpu` | [libtpu 0.0.55](https://pypi.org/project/libtpu/0.0.55/) requires a configured TPU host. Use explicit selection if the device files are hidden. |

Try `./scripts/pjrt/pjrt.sh run .pjrt rocm train examples/recipes/moe.json` or substitute `tpu`. Before comparing throughput, verify the platform, loss and device count on the intended hardware. Plugin extraction and CPU tests alone cannot validate accelerator execution.

## Offline installs and verification

Pinned downloads use the [shared cache](PJRT.md#build-and-run-on-linux-x86-64) under `${XDG_CACHE_HOME:-$HOME/.cache}/hemax/pjrt/<sha256>/`. Prime it on a connected machine or place the original files under their exact names in the installation directory. Keep the directories private. Loading a plugin executes native code.

To supply your own plugin, get its digest from a trusted source and run

```sh
./scripts/pjrt/pjrt.sh install .pjrt rocm /path/to/plugin.so "$SHA256"
```

Use a shared library for any backend or a wheel containing one `xla_cuda_plugin.so`, `xla_rocm_plugin.so` or `libtpu.so` for that platform. The installer checks the supplied file's digest and the plugin's `GetPjrtApi` export before replacing the installed file. Blood checks the PJRT ABI and platform at runtime. The CUDA `--check` command is specific to the pinned CUDA release.

Run `./scripts/checks/check_core.sh .pjrt` to verify gradients and round-trip all supported element types across two logical CPU devices in a fresh Blood package. Run `./scripts/checks/check_plugins.sh .pjrt` for offline CPU training and backend rejection tests. If CUDA artifacts are present, it also tests rejection of a damaged runtime wheel and checks bundled toolkit paths. Run `./scripts/checks/check_pjrt_cache.sh .pjrt` for concurrent installer checks.
