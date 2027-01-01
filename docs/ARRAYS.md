# Array transforms and automatic differentiation

Run `blood check && blood test` to check these transformations without a device. For a standalone Blood package that differentiates and executes a function, use [the core example](../scripts/checks/check_core.sh). The [Levanter integration](../integrations/levanter/ARRAYS.md) supplies independent comparisons.

## Array operations

[Tensor transforms](../core/indexing.blood) use static nonnegative axes and nonempty dimensions.

- `x.slice(axis, start, limit, stride)` uses an exclusive limit and a positive stride.
- `x.pad(axis, low, high, interior)` inserts zeros before, after and between elements.
- `x.concat(y, axis)` requires equal shapes on every other axis.
- `x.take_along_axis(ids, axis)` requires valid nonnegative I32 indices of the same rank as `x`. Non-indexed dimensions broadcast. A repeated index accumulates all cotangents in the operand dtype.
- [`x.bitcast(dtype)`](../core/bitcast.blood) reinterprets the bits. Changing word size adds or consumes the trailing dimension. Use `cast` for numerical conversion. U32 comparisons use unsigned order.

[`x.short_conv(weight, segments)`](../core/short_conv.blood) accepts a batch of sequences of channel vectors, weights indexed by lag and channel, and I32 segment IDs. The first tap multiplies the current position. Give each document a distinct ID within its row. The operation composes slicing, padding and masked arithmetic.

## Embedding lookups

Use `table.rows(ids)` to gather rows and accumulate their gradients in the table dtype. `table.rows_accumulating(ids, .F32)` keeps a BF16 forward lookup and sums repeated contributions in FP32 before rounding back to BF16. Both forms support nested `vmap` across independent tables.

## Scans and placement

Differentiate the step before scanning. Use `step.scan(n).lower()` for local execution or `step.scan(n).partition(mesh)` for a named mesh. Input and output names identify carried state. Supply layouts for the full time-major input shapes, including a length-`n` Boolean `enabled` array. If donation is enabled, use returned state for the next scan. [The example](../core/scan.blood) also uses `delta.constrain(["data", "model"])` to set the layout of an intermediate and its cotangent within each step. Constraints require partitioning.

Hemax uses a [data, FSDP, or 2D expert mesh](TRAINING.md#data-fsdp-and-2d-expert-meshes) to shard batches, parameters, and experts across devices. See [PJRT device assignment](PJRT.md#compile-and-run-on-several-devices) for input and output layout.

## Activation checkpointing

Wrap a pure tensor region with [a checkpoint](../core/remat.blood) to trade backward arithmetic for activation memory.

```blood
let boundary = checkpoint()
let hidden = x.dot(up)
let update = hidden.silu().dot(down)
let y = boundary.finish(update, [])
```

Use the returned `y` in the loss. Passing `[hidden]` in place of `[]` retains the first projection. Reverse mode traces a fresh copy of the required operations up to each retained value. An optimization barrier ties those operations to the incoming cotangent. The interface targets a single tensor result and first derivatives. Markers nested inside replayed regions are inlined. Measure compiled memory at the intended shape because XLA schedules the replay.

For the unrolled decoder set `remat_layers` in the training configuration. The separate `scan_layers` path already recomputes its body during the reverse loop. Choose one.

## Differentiate a recurrent step

[Recurrence](../core/recurrence.blood) transforms a pure tensor step and its pullback into forward and reverse loops. In a fresh trace, bind the single floating-point carry as the first input. Every other input is a time-major stream. The body returns one tensor of the same shape and dtype as the carry.

```blood
let h = input("state", [4, 3], .F32)
let w = input("weight", [3, 3], .F32)
let y = h.dot(w).sin()
recurrence(h, y).scan(3).scan(2).lower()
```

Here `weight` has shape `[2, 3, 3, 3]`. Supply `cot` of shape `[4, 3]` to seed the final carry. Outputs are `result`, `grad/state` and `grad/weight`. Integer or Boolean streams receive no gradient. Nested reverse loops reconstruct the inner carry history one outer iteration at a time.

Use `.partition(mesh)` in place of `.lower()` for boundary sharding. The step currently requires self-contained primitives with no linked kernels, manual intermediate constraints or captured values. This is a first-order terminal transformation. [The CPU check](../integrations/levanter/test_recurrence.py) exercises distinct matrices, inputs and masks at each position and compares every derivative with explicit unrolling.
