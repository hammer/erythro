# Run Hemax from Blood through PJRT

Blood traces a decoder, initializes its parameters, trains it and scores a held-out batch. [Partitioned training](TRAINING.md#data-fsdp-and-2d-expert-meshes) can split batches, parameters (FSDP), and routed experts across local or multi-host devices. The `hemax` binary calls the plugin’s [OpenXLA PJRT C API](https://github.com/openxla/xla/blob/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/pjrt/c/pjrt_c_api.h) through [generated Blood bindings](../pjrt/pjrt_bindings.blood). The plugin supplies XLA. The training path needs no Python, JAX, Grug or Hemax C++ runtime.

## Build and run on Linux x86-64

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library, Clang 18 (which links Blood objects and compiles the self-contained C11 trampoline `pjrt/ptx_ffi.c` with no CUDA toolkit required on CPU), Bash, curl, GNU tar, coreutils and `flock` (util-linux). From the repository root run

```sh
blood check && blood test && blood build hemax.main --release -o hemax
./scripts/pjrt/build_native.sh .pjrt
./hemax doctor .pjrt --json
./hemax probe native-check .pjrt
./hemax probe native .pjrt '{"compute":"fp32"}' '{"steps":8,"seeds":[31,17,37]}'
```

[The installer](../scripts/pjrt/pjrt_artifacts.sh) verifies the SHA-256 digests of the [GoMLX CPU archive v0.117.2](https://github.com/gomlx/pjrt-cpu-binaries/releases/tag/v0.117.2) before extracting the plugin. It checks the installation directory first. Missing files come from `${XDG_CACHE_HOME:-$HOME/.cache}/hemax/pjrt/<sha256>/` or a verified download. The CUDA installer shares the same cache. Concurrent installs lock each download and publish files by atomic rename. On a checksum error, remove only the file named in the error and retry. To exercise the offline and concurrent installation checks with the downloaded artifacts, run `./scripts/checks/check_pjrt_cache.sh .pjrt`.

The runtime loads `pjrt_cpu.so` from the installation directory. Use a trusted directory because the plugin executes native code. Let Hemax load and initialize it. The CLI retains the initialized library for subsequent sessions and assumes exclusive control of first load. Preloading the plugin or opening the first sessions concurrently is unsupported. See [other backends](PLUGINS.md) for CUDA and experimental ROCm and TPU support. Graph-only commands and ordinary Blood tests work offline without plugins.

`native-check` executes the [Blood numerical checks](../cli/native.blood). They cover first and second derivatives, top-1 and top-2 routing, ties, expert counts, FP32 accumulation of a repeated-index BF16 embedding gradient, KV-cache prefill/decode parity against full-context logits, rejection of stale or mismatched buffers, and zero leaked handles via `Pjrt.live_buffers()`.

## Train a mixture of experts on two files

```sh
moe='{"compute":"fp32","audit":true,"donate":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
trial='{"steps":24,"seeds":[31,17,37],"files":["model/llama.blood","core/trace.blood"]}'
./hemax probe native .pjrt "$moe" "$trial"
```

The first JSON argument is a [Training](../model/training.blood) recipe. Inspect its defaults with `./hemax emit config`. The second argument selects steps, distinct initialization seeds, a synthetic data seed and optionally two byte files. The defaults are eight updates, one initialization seed of zero and a data seed of zero. Unknown fields fail validation.

- The example consumes 3,072 training bytes and 128 validation bytes. Each row masks its final target. The runner rejects short files and exact row overlap across splits. Check for near-duplicates and shifted copies separately. The example tests execution on a small sample.
- Without files the runner counts up modulo the vocabulary, reserving distinct starting tokens for validation. It prepares all requested batches in host memory. Use small trials.
- [Blood initialization](../model/native_inputs.blood) derives a SplitMix64 stream from the seed and each parameter name. Scanned and unrolled layers start with the same values.
- Compare `initial_loss` and `loss` on the same validation rows. `last_train_loss` includes the training z-loss. With `audit` enabled, `expert_counts` reports final validation assignments by layer, including routing of masked positions. This recipe should assign 256 slots per layer.
- `trace_compile_ns` covers both graph traces and PJRT compilations once per invocation. Per-seed `updates_ns` includes input transfers, synchronous updates, state replacement and the last training loss read. It excludes initialization and held-out scoring. Time the whole process separately for iteration cost.

## Reuse compiled programs

For repeated trials with the same graph, set a private directory for the [executable cache](../pjrt/pjrt_cache.blood). This option uses the OpenSSL 3 runtime library (`libcrypto.so.3`). The executable cache is separate from the download cache. Try two invocations in the same shell.

```sh
export HEMAX_PJRT_CACHE_DIR="$PWD/.pjrt/compiled"
./hemax train .pjrt examples/recipes/mesh.json
./hemax train .pjrt examples/recipes/mesh.json
```

Build Hemax first with `blood build hemax.main --release -o hemax`. The first call stores the update and scorer under a file lock. The second prints two cache hits on stderr. The key includes the graph, compile options, device assignment, device kind, platform version, plugin file identity and selected environment settings. A [linked StableHLO function](../examples/kernels/README.md) becomes part of the graph. Registering external shared-library FFI handlers disables caching for that client; Blood-owned [PTX handlers](PTX.md) keep executable caching enabled because their PTX source and launch descriptor are hashed into the graph target.

Executables contain native code. Use a trusted per-host directory owned by you with mode 0700. The runtime creates the last directory if missing. A damaged entry stops the run. Remove the named file and retry. Use a fresh directory after driver or runtime changes and prune old files yourself when idle. Unset the variable to disable caching.

## Call the plugin directly

The [generator](../tools/generate_pjrt.py) uses Clang and the verified C header to measure C layouts and generate [Blood declarations](../pjrt/pjrt_bindings.blood). Only maintainers updating the bindings need Python, the C++ compiler and the header. To check for drift, run

```sh
./scripts/pjrt/pjrt_artifacts.sh --header .pjrt
python tools/generate_pjrt.py --check .pjrt/pjrt_c_api.h
./hemax probe pjrt-probe .pjrt/pjrt_cpu.so
./hemax probe pjrt-derivative .pjrt/pjrt_cpu.so
```

The two Blood commands load the plugin directly. The [derivative example](../pjrt/pjrt_derivative.blood) checks that the derivative of x³ at 2 is 12. With the [CUDA environment](PLUGINS.md#nvidia) active and one GPU visible, substitute `.pjrt/pjrt_cuda.so`. Use `./hemax probe native-check .pjrt` to exercise changing inputs, asynchronous submission, donation and stale buffer rejection.

## Use PJRT in a Blood workload

[The binding](../pjrt/pjrt.blood) uses the [generated service](../pjrt/pjrt_bindings.blood) for `@indirect` calls. [The entry point](../cli/main.blood) provides the FFI capability. A linear client must be closed exactly once. Inside that scope, a new workload can follow this pattern from [the native runner](../cli/native.blood).

```blood
let p = open_pjrt(dir)?
defer close_pjrt(move p)
let program = provide { Trace.Local } { p.prepare(differential_probe().lower())? }
let feed: Map<str, u64> = Map.new()
feed.insert("x", p.put_f32([3, 4], Vec.filled<f32>(12, 0.0))?)
feed.insert("v", p.put_f32([3, 4], Vec.filled<f32>(12, 1.0))?)
let result = p.execute(program, feed)?
let .Some(loss) = result.lookup("loss") else { fail PjrtError.InvalidFeed }
assert p.read_f32(loss, [])? == [9.0]
```

Blood checks names, shapes and dtypes at dispatch. [Host transfers](../pjrt/pjrt_transfers.blood) support FP32 and signed int32 slices and native-endian bytes for all port types. The [runtime](../pjrt/pjrt_execution.blood) waits on completion events. Keep each client on its opening thread. After a donated update take the **returned** state and call `p.keep(state)?` to release the remaining buffers in that client. Closing the linear client drains launches and releases buffers and programs. Individual buffer handles are checked at runtime.

### Compile and run on several devices

Use `open_cpu_mesh(dir, n)` or `open_cuda_mesh(dir, n)` for local devices, or `open_cluster_mesh(dir, backend, partitions, cluster)` for multi-host CUDA meshes, with an artifact that declares one mesh axis of size `n`. The [shared encoder](../pjrt/pjrt_options.blood) follows [go-xla’s Shardy example](https://github.com/gomlx/go-xla/blob/main/pjrt/shardy_test.go). It writes a single replica, the partition count, the ordered global PJRT device IDs and typed compiler overrides into XLA’s compile options. [The wire-format test](../pjrt/pjrt_options_tests.blood) checks the serialized bytes against independent fixtures.

For multi-host sessions, [the embedded TCP KV coordinator](../pjrt/kv_store.c) implements OpenXLA's PJRT key-value callbacks (`kv_get`, `kv_try_get`, `kv_put`), synchronizes compilation and teardown with a two-phase shutdown barrier, and maps each host's local addressable devices to their global partition slots.

For a split input, pass the global shape, contiguous data and zero-based split dimension to `p.put_i32_axis` or `p.put_f32_axis` (or a multi-axis `BufferLayout` via `p.put_f32_layout` / `p.put_local_f32_layout`). Ordinary puts replicate the value. The runtime dispatches one input list per local addressable device, waits for all local completions, and assembles split outputs in global order on read. [The training runner](../train/native.blood) handles this for single-host and [multi-host](TRAINING.md#multi-host-training) recipes.

## Submit an update and wait later

`p.execute(program, feed)?` combines `p.submit(program, feed)?` and `p.finish(move pending)?`. To overlap transfers, save the linear launch returned by `submit`, upload the following batch on the same client and finish the launch once, including on a transfer error. The runtime retains a completion event for each partition. Wait before reading results or releasing buffers. Donated inputs are consumed at submission. See [Hemax’s update loop](../train/engine.blood) for the complete lifetime and [GPU measurements](TRAINING.md#measure-gpu-performance) for the transfer options.

## Runtime boundaries

- `hemax probe native` runs on CPU. [Hemax training](PLUGINS.md) also supports CUDA (single-host and [multi-host](TRAINING.md#multi-host-training)) and has experimental ROCm and TPU loaders; on NVIDIA GPUs, `hemax probe ptx-cuda` runs standalone PTX through the CUDA Driver API without PJRT and `hemax probe native-ptx-cuda .pjrt` exercises in-process XLA FFI PTX kernels ([PTX guide](PTX.md)). `hemax doctor` probes CUDA and ROCm plugins with `preallocate = false` so diagnostics do not reserve GPU memory. The [DeepSeek pipeline](PIPELINE.md) splits layers and routed experts across device groups on one or multiple hosts.
- The [optional reference suite](../integrations/levanter/README.md) includes a NumPy worker, a second runtime, linked kernels and Levanter comparisons. The worker copies arrays back to the host on each call. Use the native runner for measurements of device-resident training.
- Two plugins can ship different XLA builds. Record the plugin, hardware, graph, cache state, synchronization points and input shapes when comparing timings.
