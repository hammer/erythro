# Run Erythro from Blood through PJRT

A Blood executable can trace a decoder, initialize its parameters, train it and score a held-out batch on a single host. The native CPU runner and [Rill](rill/README.md#local-data-parallelism) can split training batches across a local device mesh. It loads the [OpenXLA PJRT C API](https://github.com/openxla/xla/blob/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/pjrt/c/pjrt_c_api.h) through a [C++ adapter](pjrt_blood.cc). The plugin supplies XLA. The native runner needs no Python, NumPy, JAX, Marin or Grug.

## Build and run on Linux x86-64

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library, Clang 18, g++, Bash, curl, GNU tar, coreutils and `flock` (util-linux). From the repository root run

```sh
blood check && blood test && blood build --release
./build_native.sh .pjrt
./erythro native-check .pjrt
./erythro native .pjrt '{"compute":"fp32"}' '{"steps":8,"seeds":[31,17,37]}'
```

[The installer](pjrt_artifacts.sh) verifies the SHA-256 digests of the OpenXLA header and [GoMLX CPU archive v0.117.2](https://github.com/gomlx/pjrt-cpu-binaries/releases/tag/v0.117.2) before compiling or extracting anything. It checks the installation directory first. Missing files come from `${XDG_CACHE_HOME:-$HOME/.cache}/erythro/pjrt/<sha256>/` or a verified download. The CUDA installer shares the same cache. Concurrent installs lock each download and publish files by atomic rename. On a checksum error, remove only the file named in the error and retry. To exercise the offline and concurrent installation checks with the downloaded artifacts, run `./check_pjrt_cache.sh .pjrt`.

Rebuild the Blood executables and C++ adapter together when upgrading. The mesh interface uses `ep2_*` symbols. Rebuild the optional Python extension too. Use a trusted directory because both shared libraries execute in the calling process. Graph-only commands and ordinary Blood tests work without the plugin.

`native-check` executes the [Blood numerical checks](native.blood). They cover first and second derivatives, top-1 and top-2 routing, ties, expert counts, FP32 accumulation of a repeated-index BF16 embedding gradient, and rejection of stale or mismatched buffers.

## Train a mixture of experts on two files

```sh
moe='{"compute":"fp32","audit":true,"donate":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
trial='{"steps":24,"seeds":[31,17,37],"files":["llama.blood","trace.blood"]}'
./erythro native .pjrt "$moe" "$trial"
```

The first JSON argument is a [Training](training.blood) recipe. Inspect its defaults with `./erythro config`. The second argument selects steps, distinct initialization seeds, a synthetic data seed and optionally two byte files. The defaults are eight updates, one initialization seed of zero and a data seed of zero. Unknown fields fail validation.

- The example consumes 3,072 training bytes and 128 validation bytes. Each row masks its final target. The runner rejects short files and exact row overlap across splits. Check for near-duplicates and shifted copies separately. The example tests execution on a small sample.
- Without files the runner counts up modulo the vocabulary, reserving distinct starting tokens for validation. It prepares all requested batches in host memory. Use small trials.
- [Blood initialization](native_inputs.blood) derives a SplitMix64 stream from the seed and each parameter name. Scanned and unrolled layers start with the same values. The Python standalone runner uses a different generator. Use [the parity check](check_native.py) to reproduce the Blood stream in Python.
- Compare `initial_loss` and `loss` on the same validation rows. `last_train_loss` includes the training z-loss. With `audit` enabled, `expert_counts` reports final validation assignments by layer, including routing of masked positions. This recipe should assign 256 slots per layer.
- `trace_compile_ns` covers both graph traces and PJRT compilations once per invocation. Per-seed `updates_ns` includes input transfers, synchronous updates, state replacement and the last training loss read. It excludes initialization and held-out scoring. Time the whole process separately for iteration cost.

## Use PJRT in a Blood workload

[The binding](pjrt.blood) declares an `extern service` with `@indirect` calls. [The entry point](main.blood) provides the FFI capability. A linear client must be closed exactly once. Inside that scope, a new workload can follow this pattern from [the native runner](native_trial.blood).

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

Blood checks names, shapes and dtypes at dispatch. Host transfers support contiguous FP32 and signed int32 slices. BF16 computation stays inside the graph. The [shared runtime](pjrt_core.h) owns PJRT objects and waits on completion events. Keep a client on its opening thread. After a donated update take the **returned** state and call `p.keep(state)?` to release every other buffer in that client. Closing the client releases remaining buffers and programs. A scanned stack is unstacked on the host at scoring time.

### Compile and run on several devices

Use `open_cpu_mesh(dir, n)` or `open_cuda_mesh(dir, n)` with an artifact that declares one mesh axis of size `n`. The [shared encoder](pjrt_options.h) follows [go-xla’s Shardy example](https://github.com/gomlx/go-xla/blob/main/pjrt/shardy_test.go). It writes a single replica, the partition count, the ordered PJRT device IDs and typed compiler overrides into XLA’s compile options. [The wire-format test](test_pjrt_options.py) decodes them with jaxlib.

For a split input, pass the global shape, contiguous data and zero-based split dimension to `p.put_i32_axis` or `p.put_f32_axis`. Ordinary puts replicate the value. The runtime dispatches one input list per partition, waits for all devices, and assembles split outputs in global order on read. [The training runner](native_trial.blood) handles this for a [data-parallel recipe](rill/examples/mesh.json).

## Cross-check through jaxlib

[The comparison](check_native.py) independently reproduces Blood's random streams and runs the same Blood graphs through the jaxlib host. With the [core environment](VALIDATION.md#install-the-jax-cpu-environment) active, run

```sh
JAX_PLATFORMS=cpu python check_native.py --pjrt-dir .pjrt
```

It compares three losses and exact expert counts across dense, donated MoE, scanned and microbatched MoE, BF16 and local-byte trials. Both hosts use Blood's graph, so keep independent mathematical tests for the model itself.

## Optional Python host without JAX

Use this entry point for the existing paired sweep and full buffer comparisons. It uses NumPy for host arrays, [pybind11](pjrt.cc) for the same PJRT runtime and [direct.py](direct.py) for named dispatch. Install Python 3.12 with development headers and uv alongside the build tools above.

```sh
uv venv --python 3.12 .venv-pjrt
uv pip install --python .venv-pjrt/bin/python -r pjrt-requirements.txt
source .venv-pjrt/bin/activate
blood check && blood build --release
plugin=$(python build_pjrt.py --cpu .pjrt)
python check_direct.py --pjrt-plugin "$plugin"
```

The [Python build](build_pjrt.py) shares the verified header and plugin with the Blood build. Keep the printed plugin path for later runs. For an offline binding build with the pinned header already present, omit `--cpu` and supply a compatible plugin path at runtime.

[check_direct.py](check_direct.py) runs three donated updates per recipe, including a layer scan with microbatching and a BF16 expert model. It also runs an eight-partition MoE, checks a split recurrence and its derivatives, and tests types, shapes, routing, scoring, compiler errors and the absence of Marin and JAX imports. To compare every training and scoring output against single-device jaxlib, run the same check in the [core environment](VALIDATION.md#install-the-jax-cpu-environment) with the same Python ABI.

```sh
JAX_PLATFORMS=cpu .venv/bin/python check_direct.py --pjrt-plugin "$plugin" --compare-jax
```

### Compare a dense model and an MoE from Python

Both recipes spend 24 hidden channels per token in their feed-forward branches. In the sparse model, two selected experts each contribute eight channels and a shared branch adds eight more. Routing adds compute and the total parameter counts differ. The small byte sample exercises training and reproducible evaluation. Use a larger, separately curated validation set before ranking models.

```sh
dense='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":24}}'
moe='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
python verify.py --pjrt-plugin "$plugin" --through sweep \
  --control "$dense" --config "$moe" --steps 24 --files llama.blood trace.blood
```

The [validator](VALIDATION.md) checks the two graphs, runs numerical tests on the chosen runtime and compares three paired seeds. Both runtimes use the same tests. To time jaxlib separately, repeat with `.venv/bin/python` and omit `--pjrt-plugin "$plugin"`. Alternate execution order, compare input hashes and report both cold-start and steady-state costs. The last JSON line gives candidate loss minus control loss. For a single model with no preceding checks, pass `--pjrt-plugin "$plugin"` directly to [standalone.py](standalone.py).

## Runtime boundaries

- The Erythro native CLI uses the CPU plugin. [Rill also supports a CUDA client](rill/README.md#one-nvidia-gpu). Both trainers use fixed query scaling, built-in kernels and replicated training state. Multi-device training has been tested on logical CPU devices. Multi-GPU validation is pending.
- For Python trials, read results with `np.asarray(value)`. The same donation and lifetime rules apply.
- The direct runner uses built-in Blood kernels. The optional [reference kernels](reference_kernels.py), [distributed expert block](EXPERTS.md) and existing [fused Belay comparison](BELAY.md) still use JAX. Only the last of these requires Grug.
- A different plugin can mean a different XLA build. Timing this path measures the installed runtimes end to end. It cannot isolate the cost of Python dispatch or predict the runtime of a production GPU job.
