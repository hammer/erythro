# Validate a native edit

Run commands from the repository root. The first two checks work offline with [Blood and the build tools](PJRT.md#build-and-run-on-linux-x86-64). Add a PJRT plugin when you need numerical results.

## Check the graph

```sh
blood check && blood lint
blood test && blood test --engine native
blood build rill.main --release -o rill/run
./rill/run plan rill/examples/moe.json
```

Compare the [plan](../rill/README.md#first-run) before and after the edit. A change to the number of experts should affect parameter counts. Changing a seed should leave the graph alone. A changed fingerprint tells you to inspect the graph. It cannot establish mathematical correctness.

For the underlying training graph, run `blood build erythro.main --release -o erythro` followed by `./erythro train '{"scan_layers":true}'`. The JSON includes named inputs and outputs and the StableHLO module. For a smaller summary, [the optional graph tool](../tools/query.py) needs only Python’s standard library and the built executable.

## Compare a pair

```sh
./scripts/pjrt/build_native.sh .pjrt
./rill/run compare .pjrt rill/examples/compare.json
```

The [example](../rill/examples/compare.json) varies one setting. Check the losses by seed and verify that the intended intermediate changed. A routing experiment can inspect counts and [per-token assignments](../rill/README.md#observe-expert-routing). Record cold compile costs separately from updates. Recheck a promising result with different seeds and a larger held-out sample.

## Run the native suite

```sh
./scripts/checks/check_native.sh .pjrt
```

This [script](../scripts/checks/check_native.sh) builds both binaries and installs or reuses the verified CPU plugin. It runs the Blood tests, checks offline installation and plugin selection, executes a standalone derivative, trains on eight logical devices and runs the README comparison. A five-step run must reproduce the same checkpoint bytes after interruption at step two and recovery from a warm executable cache. This suite also needs Git, `cmp` and OpenSSL 3’s `libcrypto.so.3`.

[CI](../.github/workflows/cpu.yml) builds this suite from a source archive containing Blood, shell, JSON, the StableHLO examples and the CUDA lockfile. It launches the built programs with an empty environment and a nonexistent search path. A different job installs Python and exercises the [independent references](../integrations/levanter/README.md).

## Where to test a change

| Change | First check |
| --- | --- |
| Shape rules, trace, gradient or lowering | A Blood `*_tests.blood` case near the implementation. Use [seeded tests](../core/properties_tests.blood) for shape families. |
| PJRT ownership or execution | [Native checks](../cli/native.blood) with actual inputs, donation and a real plugin |
| Kernel substitution | [Paired training and a zero-gradient control](../examples/kernels/README.md) with `./scripts/checks/check_kernels.sh .pjrt` |
| Training or state recovery | [Rill examples](../rill/examples/) and the uninterrupted versus resumed comparison above |
| New mathematical behavior | An independent numerical expectation. See the [reference suite](../integrations/levanter/VALIDATION.md#where-to-test-a-change) for finite differences and comparisons. |
| Device-specific behavior | [GPU checks](../rill/README.md#measure-gpu-performance) on the intended backend |

## Use Erythro without the decoder

```sh
./scripts/pjrt/build_native.sh .pjrt
./scripts/checks/check_core.sh .pjrt
```

[This example](../scripts/checks/check_core.sh) creates an independent workspace with `core/` and `pjrt/`. It verifies that a pure `erythro_core` package traces and lowers with no FFI capability, then builds a small `erythro_pjrt` application that differentiates a sum of squares, compiles the result, transfers `[3, -2]` and checks that the gradient is `[6, -4]`. It also checks the supported element types and a partitioned program. Use its manifests and `main.blood` as a starting point.

## How a training step reaches XLA

| Stage | Implementation |
| --- | --- |
| Describe an update | [Rill’s model](../rill/model/llama.blood) and [optimizer](../rill/model/optimizer.blood) build operations on [traced tensors](../core/trace.blood). |
| Differentiate and transform | [Reverse mode](../core/autodiff.blood) sums cotangents. [Scans](../core/scan.blood) and [sharding](../core/sharding.blood) describe repeated work and placement. |
| Compile | [StableHLO lowering](../core/stablehlo.blood) produces a module. [Blood bindings](../pjrt/pjrt_bindings.blood) call the plugin’s C API to compile it for the requested devices. |
| Execute | [Rill](../rill/engine.blood) supplies named buffers to [PJRT](../pjrt/pjrt_execution.blood), waits for completion and replaces donated state with the returned buffers. |
