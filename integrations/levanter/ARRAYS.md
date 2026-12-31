# Reference checks for array programs

Start with [the array operations](../../docs/ARRAYS.md) and install the [JAX CPU environment](VALIDATION.md#install-the-jax-cpu-environment). Run from the repository root with the environment active.

```sh
blood build erythro.main --release -o erythro
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 python -m unittest discover -s integrations/levanter -p 'test_indexing.py'
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 python -m unittest discover -s integrations/levanter -p 'test_partition.py'
JAX_PLATFORMS=cpu python -m unittest discover -s integrations/levanter -p 'test_remat.py'
python integrations/levanter/check_distributed.py
```

The [indexing test](test_indexing.py) runs two nested batch transforms and compares the output, pullback and tangent against JAX. Its gather uses repeated indices, with singleton dimensions on both operands. [The scan test](test_partition.py) checks discarded batches containing NaNs and confirms XLA donates only the recurrent weights.

The rematerialization test compares gradients, forward outputs and XLA temporary allocations on a six-block MLP. When supplying I64 inputs to JAX, set `JAX_ENABLE_X64=1`.

## Distributed execution

[The distributed check](check_distributed.py) starts two processes on loopback with two logical CPU devices each. It tests a gradient update over five batches, an embedding lookup with repeated IDs and a two-layer decoder. This checks process boundaries and collective execution on a single host. Cross-host GPU fabrics and failure recovery still need qualification.

For a standalone job, every process should enter [`distributed_runtime`](host.py) with the same coordinator address and process count, a distinct rank and its local device IDs, before using JAX devices. In a trainer that already initialized JAX, call `Runtime.global_mesh(backend)` instead. Pass this runtime to `jit` for a partitioned program whose mesh spans all devices. Every process must issue the same sequence of collective operations.

For the [two-host check](https://github.com/hammer/erythro/issues/4#issuecomment-8239782104), use two machines in the same isolated private network with one GPU each and the same Erythro build. Set `COORDINATOR` on both hosts to the first host’s private IP and port. Set `RANK` to 0 there and 1 on the other. Launch both workers together.

```sh
JAX_PLATFORMS=cuda,cpu NCCL_IB_DISABLE=1 .venv/bin/python integrations/levanter/check_distributed.py "$COORDINATOR" "$RANK" gpu
```

The reference decoder runs on CPU. This command checks ordinary network transport. Leave interconnect performance testing for a separate run with the appropriate fabric enabled.

Pass an existing globally sharded array, a NumPy array covering the global shape, or a callable that reads a given global index from local storage. The callback sees only addressable slices. Outputs remain distributed. Use `value.addressable_shards` to consume local results and call `to_host(value)` on every rank when a small global result is needed on all hosts.

## Convolution and embedding gradients

For an independent FP32 and BF16 check against Levanter, load the [pinned Belay environment](BELAY.md) and run `JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_short_conv.py`.

The dense Belay trainer uses FP32 accumulation by default. Choose `--link-embedding` to match Grug’s per-shard rounding under partitioning. This uses [a custom VJP](../../core/trace.blood) to call [Grug’s pullback](packed.py), which rounds each local FP32 scatter result to the table dtype before cross-shard reduction. The two orders can produce different BF16 gradients. In the [Belay environment](BELAY.md), run `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python integrations/levanter/check_embedding.py` to compare the linked lookup and gradient with Grug.

## Recurrence

For a [Kimi Delta Attention state pass](../../rill/model/kda.blood), use the [Belay environment](BELAY.md) and run `JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_kda.py`. Grug prepares three 32-token chunks per group and differentiates the preparation. Blood advances the FP32 state and computes the pullback over chunks. A row of the carry accumulates the contraction of the readouts with a supplied seed. Differentiating with respect to that seed recovers all per-token outputs for comparison with Grug’s token recurrence. This tests the state equations, output and gradients, including resets within and across chunks. It still requires Grug for the preparatory matrices and does not implement a fused GPU kernel.

## Mix residuals across decoder blocks

Pass `--attn-res-blocks N` to [belay.py](belay.py) for Grug’s standard Block AttnRes schedule. [ResidualHistory](../../rill/model/attn_res.blood) stores the completed sums and their query scores. Each attention and MLP branch contributes to a running partial sum. The following sublayer reads a per-token weighted mixture of completed sums and the partial. At layer zero the embeddings become the first completed sum. An additional query supplies the final layer norm input.

Use unrolled global layers without `--scan-layers`, `--sliding-window` or `--remat-layers` because multiple history values cross each layer boundary. The query vectors support AdamW and the grouped MuonH recipe, which assigns them to Adam with one tenth the Adam learning rate and no decay. The implementation traces an explicit softmax per gate. It covers the regular block schedule and excludes custom block starts, separate key/value history gates and auxiliary gate losses.

In the [Belay environment](BELAY.md), run `JAX_NUM_CPU_DEVICES=1 JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_attn_res.py` to compare 33 gates and their pullbacks with the pinned Grug implementation. On a GPU host use `CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda,cpu .venv/bin/python integrations/levanter/check_attn_res.py`. The two-row probe fits a single device. [The decoder check](check_variants.py) also perturbs the zero-initialized queries before comparing every parameter gradient in FP32 and BF16.
