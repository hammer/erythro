# Erythro

Erythro is an experimental array compiler written in [Blood](https://blood-lang.org/). It traces a model, builds its derivatives, and emits a typed [StableHLO](https://openxla.org/stablehlo/spec) module that XLA can execute. The first application is a small training step from [Levanter](https://github.com/marin-community/marin/tree/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter).

[blax](https://github.com/esshka/blax) inspired this project. Erythro started in an empty Blood package and uses its own representation, transforms and lowering. It shares no code or history with blax. [Marin logbook #230](https://github.com/marin-community/marin-logbooks/issues/230) tracks both experiments.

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

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), Clang 16 or newer, Python 3.12 and uv. The Blood package pins the compiler. There are no third-party Blood dependencies.

```sh
blood check
blood lint
blood test --engine native
blood build --release
./erythro llama | python3 -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
uv venv --python 3.12
uv pip install -r requirements.txt
JAX_PLATFORMS=cpu uv run --no-project --python .venv/bin/python python -m unittest -v test_core
```

Use `./erythro custom '{"layers":1,"length":4}'` for a different static decoder. The [configuration](llama.blood) requires positive dimensions, an even head width and complete groups of query heads per key/value head. Run only trusted configurations and modules. The CLI writes JSON with named inputs, outputs and MLIR to standard output.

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
| [Host](host.py) | Python checks the named buffers, uses JAX for device discovery and transfer, and passes Blood's MLIR directly to jaxlib. Reuse the returned executable. |

The code uses Blood's typed effects, exhaustive matching, derived JSON codecs, native property tests and the current compiler's chained tensor methods. Blood is pre-alpha. The only tested target here is one logical XLA CPU device. Shapes are static and nonempty. Inputs use valid nonnegative token IDs. The model consumes weights initialized outside Blood. The implementation specializes a subset of JAX's array transforms. General Python tracing, automatic sharding, accelerator kernels, random key generation, checkpoint I/O and differentiation through the lowered loop remain open.
