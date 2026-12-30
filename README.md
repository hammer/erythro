# Erythro

Erythro is an experimental array compiler written in [Blood](https://blood-lang.org/). It implements a small set of JAX-style transformations and uses them to train a two-layer [Levanter](https://github.com/marin-community/marin/tree/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter) decoder on CPU. It can also run the dense Marin Belay training step on eight H100s with synthetic data. The graph, derivatives, batching, loop and sharding annotations come from Blood. A Python host hands the generated [StableHLO](https://openxla.org/stablehlo/spec) program to XLA.

[blax](https://github.com/esshka/blax) inspired this project. Erythro started in an empty Blood package and shares no code or history with blax. [Marin logbook #230](https://github.com/marin-community/marin-logbooks/issues/230) tracks both experiments.

**[Run Belay and time an edit](BELAY.md)** or read the [GPU experiments](https://github.com/hammer/erythro/issues/1#issuecomment-8237555073). The paired benchmark uses the same parameters and batches for Blood and Marin’s Grug JAX step. Validation on the release training stream and Paloma remains open.

For the earlier CPU experiments, read the [results](RESULTS.md) or [reproduce the comparisons](REPRODUCE.md). The FP32 decoder matched Levanter within tolerance on one and four logical CPU devices. In mixed precision, checking only the forward pass would have missed errors in the backward pass. [Training on changing batches](trajectory.py) shows how those differences affect AdamW updates.

## From arrays to a training step

| Example | What it exercises |
| --- | --- |
| [Belay vanilla-d512](training.blood) | Normalized queries and keys, z-loss, batched target gather, scheduled AdamW, state donation and optional gradient accumulation on a named mesh |
| [Packed Llama](llama.blood) | Token embedding, rotary positions, grouped or multi-head attention, RMS normalization, gated MLP, document boundaries, weighted next-token loss and every parameter gradient |
| [AdamW loop](scan.blood) | Carry weights, moments and a step counter through a compiled loop. Disable individual updates at runtime. |
| [Partitioned decoder](sharding.blood) | Describe input and output layouts over two data shards and two model shards. XLA partitions the program. |
| [Snowball experts](snowball.blood) | Choose two of four experts per token, including ties, and differentiate through their outputs. Gather only the selected expert weights. |
| [Mochi and Grug](workloads.blood) | Clipped policy loss with masked inputs, and the local Muon matrix update mapped over layers and experts |

## Read a program

```blood
provide { Trace.Local } {
    let x = input("x", [8, 4], .F32)
    let w = input("w", [6, 4], .F32)
    let y = linear(x, w).silu()
    let loss = y.mul(y).total()
    let dw = grad(loss, [w])[0]
    let model = freeze([loss.named("loss"), dw.named("dw")])
    let artifact = model.vmap(3)?.lower()
    std.sys.Stdio.write_out(std.json.encode(artifact))?
}
```

Here each of three examples gets independent weights and a gradient. The batch transform adds leading dimensions to the instructions, including the matrix products. A shared weight across multiple tokens needs just the original `linear` call.

## Run on Linux x86-64

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), Clang 18, Python 3.12 and uv. The Blood package pins the compiler. There are no third-party Blood dependencies.

```sh
blood check
blood lint
blood test --engine native
blood build --release
./erythro llama | python3 -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
JAX_PLATFORMS=cpu uv run --no-project --python .venv/bin/python python -m unittest -v test_core
```

Use `./erythro custom '{"layers":1,"length":4}'` for a different static decoder. Use the [configuration](llama.blood) with positive dimensions, an even head width and complete groups of query heads per key/value head. The CLI writes JSON with named inputs, outputs and MLIR to standard output.

```python
import numpy as np
from host import jit

f = jit("diff")
x = np.full((2, 3, 4), 0.25, dtype=np.float32)
print(f({"x": x, "v": np.ones_like(x)})["hvp"])
```

## What runs where

| Part | Responsibility |
| --- | --- |
| [Trace](trace.blood) | A scoped Blood service owns typed equations. Tensor handles are local to a single trace. Explicit broadcasts identify which axes a pullback must sum. |
| [Differentiation](autodiff.blood) | Reverse mode accumulates cotangents at shared values, including scatter-add for repeated indices. `jvp` transposes the pullback again. This costs extra graph space. |
| [Batching](program.blood) | `vmap` maps every operand over the same new leading axis. Maps nest. Row gather/scatter return an explicit map error. |
| [Lowering](stablehlo.blood) and [scan](scan.blood) | Emit StableHLO. A stateful step can fold over time-major inputs in a compiled loop. A runtime flag skips each disabled step, including its optimizer update. |
| [Sharding](sharding.blood) | Explicit Shardy layouts on the module boundary. The [mesh runner](mesh.py) executes the partitions and checks local replicas. |
| [Host](host.py) | Python checks the named buffers, uses JAX for local device discovery and transfer, and passes the emitted MLIR directly to jaxlib. Reuse the returned executable. |

## Scope

The [0.0.28 release](https://github.com/anomalyco/blood/releases/tag/v0.0.28) includes changes to type checking of chained methods and a faster path in `std.f32.pow`, used for attention scaling. The implementation uses Blood's typed effects, exhaustive matching, derived JSON codecs and seeded property tests. Blood is pre-alpha. Textual StableHLO and the jaxlib client are version-sensitive.

Shapes are static and nonempty. Token IDs must be in range. Weights come from the caller. Run the CLI and host only on trusted inputs. The examples run in one process on one Linux machine. The Belay harness uses Grug to initialize weights and supports local paired checkpoints. General Python tracing, arbitrary pytrees, native device management, specialized GPU kernels in the Blood path, random key generation, distributed checkpoint storage, inter-device expert dispatch and differentiation through the lowered loop remain open. Keep using JAX for production training.
