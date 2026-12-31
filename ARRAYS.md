# Array transforms and distributed execution

Use the CPU installation from the [README](README.md). Rebuild after editing the Blood package.

```sh
blood check && blood lint && blood test && blood test --engine native
blood build --release
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 .venv/bin/python -m unittest test_indexing test_partition
.venv/bin/python check_distributed.py
```

The [indexing test](test_indexing.py) runs two nested batch transforms and compares the output, pullback and tangent against JAX. Its gather uses repeated indices, with singleton dimensions on both operands. [The scan test](test_partition.py) checks discarded batches containing NaNs and confirms XLA donates only the recurrent weights.

## Array operations

[Tensor transforms](core/indexing.blood) use static nonnegative axes and nonempty dimensions.

- `x.slice(axis, start, limit, stride)` uses an exclusive limit and a positive stride.
- `x.pad(axis, low, high, interior)` inserts zeros before, after and between elements.
- `x.concat(y, axis)` requires equal shapes on every other axis.
- `x.take_along_axis(ids, axis)` requires valid nonnegative I32 indices of the same rank as `x`. Non-indexed dimensions broadcast. A repeated index accumulates all cotangents in the operand dtype.
- [`x.bitcast(dtype)`](core/bitcast.blood) reinterprets the bits. Changing word size adds or consumes the trailing dimension. Use `cast` for numerical conversion. Run with `JAX_ENABLE_X64=1` when supplying I64 inputs. U32 comparisons use unsigned order.

[`x.short_conv(weight, segments)`](core/short_conv.blood) accepts a batch of sequences of channel vectors, weights indexed by lag and channel, and I32 segment IDs. The first tap multiplies the current position. Give each document a distinct ID within its row. The operation composes slicing, padding and masked arithmetic. For an independent FP32 and BF16 check against Levanter, load the [pinned Belay environment](BELAY.md) and run `JAX_PLATFORMS=cpu .venv/bin/python check_short_conv.py`.

## Embedding lookups

Use `table.rows(ids)` to gather rows and accumulate their gradients in the table dtype. `table.rows_accumulating(ids, .F32)` keeps a BF16 forward lookup and sums repeated contributions in FP32 before rounding back to BF16. Both forms support nested `vmap` across independent tables.

The dense Belay trainer uses FP32 accumulation by default. Choose `--link-embedding` to match Grug’s per-shard rounding under partitioning. This uses [a custom VJP](core/trace.blood) to call [Grug’s pullback](packed.py), which rounds each local FP32 scatter result to the table dtype before cross-shard reduction. The two orders can produce different BF16 gradients. In the [Belay environment](BELAY.md), run `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python check_embedding.py` to compare the linked lookup and gradient with Grug.

## Scans and placement

Differentiate the step before scanning. Use `step.scan(n).lower()` for local execution or `step.scan(n).partition(mesh)` for a named mesh. Input and output names identify carried state. Supply layouts for the full time-major input shapes, including a length-`n` Boolean `enabled` array. If donation is enabled, use returned state for the next scan. [The example](core/scan.blood) also uses `delta.constrain(["data", "model"])` to set the layout of an intermediate and its cotangent within each step. Constraints require partitioning.

[The distributed check](check_distributed.py) starts two processes on loopback with two logical CPU devices each. It tests a gradient update over five batches, an embedding lookup with repeated IDs and a two-layer decoder. This checks process boundaries and collective execution on a single host. Cross-host GPU fabrics and failure recovery still need qualification.

For a standalone job, every process should enter [`distributed_runtime`](host.py) with the same coordinator address and process count, a distinct rank and its local device IDs, before using JAX devices. In a trainer that already initialized JAX, call `Runtime.global_mesh(backend)` instead. Pass this runtime to `jit` for a partitioned program whose mesh spans all devices. Every process must issue the same sequence of collective operations.

For the [two-host check](https://github.com/hammer/erythro/issues/4#issuecomment-8239782104), use two machines in the same isolated private network with one GPU each and the same Erythro build. Set `COORDINATOR` on both hosts to the first host’s private IP and port. Set `RANK` to 0 there and 1 on the other. Launch both workers together.

```sh
JAX_PLATFORMS=cuda,cpu NCCL_IB_DISABLE=1 .venv/bin/python check_distributed.py "$COORDINATOR" "$RANK" gpu
```

The reference decoder runs on CPU. This command checks ordinary network transport. Leave interconnect performance testing for a separate run with the appropriate fabric enabled.

Pass an existing globally sharded array, a NumPy array covering the global shape, or a callable that reads a given global index from local storage. The callback sees only addressable slices. Outputs remain distributed. Use `value.addressable_shards` to consume local results and call `to_host(value)` on every rank when a small global result is needed on all hosts.

## Activation checkpointing

Wrap a pure tensor region with [a checkpoint](core/remat.blood) to trade backward arithmetic for activation memory.

```blood
let boundary = checkpoint()
let hidden = x.dot(up)
let update = hidden.silu().dot(down)
let y = boundary.finish(update, [])
```

Use the returned `y` in the loss. Passing `[hidden]` in place of `[]` retains the first projection. Reverse mode traces a fresh copy of the required operations up to each retained value. An optimization barrier ties those operations to the incoming cotangent. The interface targets a single tensor result and first derivatives. Markers nested inside replayed regions are inlined. Measure compiled memory at the intended shape because XLA schedules the replay.

Run `.venv/bin/python -m unittest test_remat` to compare the output, gradients and XLA temporary allocation on a six-block MLP. For the unrolled decoder, pass `--remat-layers` to [belay.py](belay.py) or set `remat_layers` in the training configuration. The separate `--scan-layers` path already recomputes its body during the reverse loop. Choose one.

## Differentiate a recurrent step

[Recurrence](core/recurrence.blood) transforms a pure tensor step and its pullback into forward and reverse loops. In a fresh trace, bind the single floating-point carry as the first input. Every other input is a time-major stream. The body returns one tensor of the same shape and dtype as the carry.

```blood
let h = input("state", [4, 3], .F32)
let w = input("weight", [3, 3], .F32)
let y = h.dot(w).sin()
recurrence(h, y).scan(3).scan(2).lower()
```

Here `weight` has shape `[2, 3, 3, 3]`. Supply `cot` of shape `[4, 3]` to seed the final carry. Outputs are `result`, `grad/state` and `grad/weight`. Integer or Boolean streams receive no gradient. Nested reverse loops reconstruct the inner carry history one outer iteration at a time.

Use `.partition(mesh)` in place of `.lower()` for boundary sharding. The step currently requires self-contained primitives with no linked kernels, manual intermediate constraints or captured values. This is a first-order terminal transformation. [The CPU check](test_recurrence.py) exercises distinct matrices, inputs and masks at each position and compares every derivative with explicit unrolling.

For a [Kimi Delta Attention state pass](rill/model/kda.blood), use the [Belay environment](BELAY.md) and run `JAX_PLATFORMS=cpu .venv/bin/python check_kda.py`. Grug prepares three 32-token chunks per group and differentiates the preparation. Blood advances the FP32 state and computes the pullback over chunks. A row of the carry accumulates the contraction of the readouts with a supplied seed. Differentiating with respect to that seed recovers all per-token outputs for comparison with Grug’s token recurrence. This tests the state equations, output and gradients, including resets within and across chunks. It still requires Grug for the preparatory matrices and does not implement a fused GPU kernel.

## Mix residuals across decoder blocks

Pass `--attn-res-blocks N` to [belay.py](belay.py) for Grug’s standard Block AttnRes schedule. [ResidualHistory](rill/model/attn_res.blood) stores the completed sums and their query scores. Each attention and MLP branch contributes to a running partial sum. The following sublayer reads a per-token weighted mixture of completed sums and the partial. At layer zero the embeddings become the first completed sum. An additional query supplies the final layer norm input.

Use unrolled global layers without `--scan-layers`, `--sliding-window` or `--remat-layers` because multiple history values cross each layer boundary. The query vectors support AdamW and the grouped MuonH recipe, which assigns them to Adam with one tenth the Adam learning rate and no decay. The implementation traces an explicit softmax per gate. It covers the regular block schedule and excludes custom block starts, separate key/value history gates and auxiliary gate losses.

In the [Belay environment](BELAY.md), run `JAX_NUM_CPU_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python check_attn_res.py` to compare 33 gates and their pullbacks with the pinned Grug implementation. On a GPU host use `CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu .venv/bin/python check_attn_res.py`. The two-row probe fits a single device. [The decoder check](check_variants.py) also perturbs the zero-initialized queries before comparing every parameter gradient in FP32 and BF16.
