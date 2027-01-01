# Validate a native edit

Run commands from the repository root. The first two checks work offline with [Blood and the build tools](PJRT.md#build-and-run-on-linux-x86-64). Add a PJRT plugin when you need numerical results.

## Check the graph

```sh
blood check && blood lint
blood test && blood test --engine native
blood build hemax.main --release -o hemax
./hemax plan examples/recipes/moe.json
```

Compare the [plan](TRAINING.md#first-run) before and after the edit. A change to the number of experts should affect parameter counts. Changing a seed should leave the graph alone. A changed fingerprint tells you to inspect the graph. It cannot establish mathematical correctness.

For the underlying training graph, run `./hemax emit train '{"scan_layers":true}'`. The JSON includes named inputs and outputs and the StableHLO module. For a smaller summary, [the optional graph tool](../tools/query.py) needs only Python’s standard library and the built executable.

## Compare a pair

```sh
./scripts/pjrt/build_native.sh .pjrt
./hemax compare .pjrt examples/recipes/compare.json
```

The [example](../examples/recipes/compare.json) varies one setting. Check the losses by seed and verify that the intended intermediate changed. A routing experiment can inspect counts and [per-token assignments](TRAINING.md#observe-expert-routing). Record cold compile costs separately from updates. Recheck a promising result with different seeds and a larger held-out sample.

## Run the native suite

```sh
./scripts/checks/check_native.sh .pjrt
```

This [script](../scripts/checks/check_native.sh) builds `hemax` and installs or reuses the verified CPU plugin. It runs the Blood tests, verifies offline PTX emission, checks offline installation and plugin selection, executes a standalone derivative, verifies StableHLO and PTX kernel binding guardrails, trains on eight logical devices and runs the README comparison. A five-step run must reproduce the same checkpoint bytes after interruption at step two and recovery from a warm executable cache. This suite also needs Git, `cmp` and OpenSSL 3’s `libcrypto.so.3`.

[CI](../.github/workflows/cpu.yml) builds this suite from a source archive containing Blood, C (`pjrt/ptx_ffi.c`), shell, JSON, the StableHLO examples and the CUDA lockfile. It launches the built programs with an empty environment and a nonexistent search path. Separate jobs install NumPy or JAX to exercise training checks, diagnostics, ATE-Bench and the [independent references](../integrations/levanter/README.md).

## Where to test a change

| Change | First check |
| --- | --- |
| Shape rules, trace, gradient or lowering | A Blood `*_tests.blood` case near the implementation. Use [seeded tests](../core/properties_tests.blood) for shape families. |
| PJRT ownership or execution | [Native checks](../cli/native.blood) with actual inputs, donation and a real plugin |
| Kernel substitution | [Paired training and a zero-gradient control](../examples/kernels/README.md) with `./scripts/checks/check_kernels.sh .pjrt` |
| PTX emission, CUDA Driver or PTX FFI | `ptx/`, `cuda/` and `pjrt/ptx_ffi_tests.blood` tests, `./scripts/checks/check_kernels.sh --check-spills --ptx all`, and GPU probes `hemax probe ptx-cuda` / `native-ptx-cuda` ([PTX guide](PTX.md)) |
| Tokenizer, corpus, generation or `doctor` | `tokenizer/` and `corpus/` Blood tests plus `scripts/train/check_{tokenizer,parquet,generate,doctor}.py` |
| HF export and serving configs | `./hemax export-check HF_DIR [--spec SPEC_JSON] [--marin-upload] [--headers-only]` (pure Blood streaming `.safetensors`, `config.json`, `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, FP32 MoE router bias, and Marin OpenMDW upload checks) |
| LCE and SFT updates | [Run the staged example](TRAINING.md#extend-context-and-fine-tune) and check shifted labels, gradients, restarts and uneven device counts with `python3 scripts/train/check_run.py --pjrt-dir .pjrt` |
| [RL](TRAINING.md#learn-from-rewards) | `blood test` exercises group, mask and lag checks. `python3 scripts/train/check_run.py --pjrt-dir .pjrt` compares sampled log probabilities, clipped loss and an Adam moment to NumPy, then checks two-device replay and exact resume. |
| SFT data masking and tokenization | `./hemax audit-sft PATH [--tokenizer PATH] [--model-dir DIR] [--bos-id N] [--eot-ids CSV]` (pure Blood streaming `.json`/`.jsonl`/`.gz`/`.zst`/`.parquet`/`.txt` audit) |
| Checkpoint and activation dump diffs | `./hemax diff LEFT RIGHT [--rtol F] [--atol F] [--strict-dtype] [--fail-on-diff]` (pure Blood 2 MiB streaming `.safetensors` and `.npy` diff in natural layer order) |
| Marin pre-launch CPU/1-GPU gates | `uvx --from git+https://github.com/hammer/hemax hemax-marin CONFIG [--export-spec \| --run-preflight \| --remote-export-check]`, `jax_audits.py` (`audit_jax_pytree_slots`, `check_jax_moe_remat_routes`, `capture_step_for_hemax`, `verify_belay_step_and_schedule`), `preflight.py`, `sft_rl_audit.py`, `replay_nvfp4.py`, `check_kernel_contracts.py [--cuda]`, and `test_remat.py` |
| Training or state recovery | [Example recipes](../examples/recipes/) and the uninterrupted versus resumed comparison above |
| New mathematical behavior | An independent numerical expectation. See the [reference suite](../integrations/levanter/VALIDATION.md#where-to-test-a-change) for finite differences and comparisons. |
| Device-specific behavior | [GPU checks](TRAINING.md#measure-gpu-performance) on the intended backend |

## Use Hemax without the decoder

```sh
./scripts/pjrt/build_native.sh .pjrt
./scripts/checks/check_core.sh .pjrt
```

[This example](../scripts/checks/check_core.sh) creates an independent workspace with `core/`, `ptx/` and `pjrt/` (including `pjrt/ptx_ffi.c`). It verifies that a pure `hemax_core` package traces and lowers with no FFI capability, then builds a small `hemax_pjrt` application that differentiates a sum of squares, compiles the result, transfers `[3, -2]` and checks that the gradient is `[6, -4]`. It also checks the supported element types and a partitioned program. Use its manifests and `main.blood` as a starting point.

## How a training step reaches XLA

| Stage | Implementation |
| --- | --- |
| Describe an update | [The decoder](../model/llama.blood) and [optimizer](../model/optimizer.blood) build operations on [traced tensors](../core/trace.blood). |
| Differentiate and transform | [Reverse mode](../core/autodiff.blood) sums cotangents. [Scans](../core/scan.blood) and [sharding](../core/sharding.blood) describe repeated work and placement. |
| Compile | [StableHLO lowering](../core/stablehlo.blood) produces a module. [Blood bindings](../pjrt/pjrt_bindings.blood) call the plugin’s C API to compile it for the requested devices. |
| Execute | [The training engine](../train/engine.blood) supplies named buffers to [PJRT](../pjrt/pjrt_execution.blood), waits for completion and replaces donated state with the returned buffers. |
