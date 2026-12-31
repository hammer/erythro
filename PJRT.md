# Run Erythro without JAX or Grug

A single-device trial can now go directly from Blood to OpenXLA. [The C++ binding](pjrt.cc) loads the PJRT C API and compiles the StableHLO program. [The Python adapter](direct.py) checks named ports and holds device buffers between training steps. NumPy supplies initialization, examples and host-side checks. The plugin still contains XLA. This path runs a small dense or [mixture-of-experts decoder](MOE.md) without a Python model implementation.

## Build and check on Linux x86-64

Use Python 3.12 with its development headers, uv, curl, g++ and Clang 18. Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library. Run these commands from the repository root.

```sh
uv venv --python 3.12 .venv-pjrt
uv pip install --python .venv-pjrt/bin/python -r pjrt-requirements.txt
source .venv-pjrt/bin/activate
blood check && blood build --release
plugin=$(python build_pjrt.py --cpu .venv-pjrt/plugin)
python check_direct.py --pjrt-plugin "$plugin"
```

The [build command](build_pjrt.py) uses the [GoMLX CPU release v0.117.2](https://github.com/gomlx/pjrt-cpu-binaries/releases/tag/v0.117.2) and the [OpenXLA C header](https://github.com/openxla/xla/blob/571b44e57674194ab441648fa3feb3f43e43ef2a/xla/pjrt/c/pjrt_c_api.h) from its exact source revision. It checks SHA-256 before extracting the library or compiling the extension. It prints the plugin path on success. Keep that path for later runs. Only load trusted libraries. For an offline build with the pinned header already present, omit `--cpu` and supply your own compatible plugin path when running.

[check_direct.py](check_direct.py) runs three donated updates per recipe, including a layer scan with microbatching and a BF16 expert model. It checks host data types, shapes, routing, scoring, compiler errors and the absence of Marin and JAX imports. To compare every returned array against jaxlib, run the same check in the [core environment](README.md#try-it-on-cpu) with the same Python ABI.

```sh
JAX_PLATFORMS=cpu .venv/bin/python check_direct.py --pjrt-plugin "$plugin" --compare-jax
```

## Compare a dense model and an MoE

Both recipes spend 24 hidden channels per token in their feed-forward branches. In the sparse model, two selected experts each contribute eight channels and a shared branch adds eight more. Routing adds compute and the total parameter counts differ. The small byte sample exercises training and reproducible evaluation. Use a larger, separately curated validation set before ranking models.

```sh
dense='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":24}}'
moe='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
python verify.py --pjrt-plugin "$plugin" --through sweep \
  --control "$dense" --config "$moe" --steps 24 --files llama.blood trace.blood
```

The [validator](VALIDATION.md) checks the two graphs, runs numerical tests on the chosen runtime and compares three paired seeds. Both runtimes use the same tests. To time jaxlib separately, repeat with `.venv/bin/python` and omit `--pjrt-plugin "$plugin"`. Alternate execution order, compare input hashes and report both cold-start and steady-state costs. The last JSON line gives candidate loss minus control loss. For a single model with no preceding checks, pass `--pjrt-plugin "$plugin"` directly to [standalone.py](standalone.py).

## Runtime boundaries

- The direct adapter targets the first local device and rejects partitioned graphs. The tested plugin and workflow use CPU. GPU throughput, device memory and driver behavior require separate validation.
- State stays in PJRT buffers between updates. Read results with `np.asarray(value)`. Donation can invalidate old buffers, so advance using the returned state. Execution waits for a completion event on every step. Scoring a scanned stack currently reads stacked parameters back to the host to unroll its layers.
- The direct runner uses built-in Blood kernels. The optional [reference kernels](reference_kernels.py), [distributed expert block](EXPERTS.md) and existing [fused Belay comparison](BELAY.md) still use JAX. Only the last of these requires Grug.
- A different plugin can mean a different XLA build. Timing this path measures the installed runtimes end to end. It cannot isolate the cost of Python dispatch or predict the runtime of a production GPU job.
