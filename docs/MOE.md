# Train a mixture of experts

The [Blood decoder](../model/llama.blood) can replace a dense feed-forward layer with a router and a bank of SwiGLU experts. [Build Hemax](TRAINING.md#first-run) and install a CPU plugin first. Run the following from the repository root.

## Compare a dense and a sparse decoder

This comparison holds the active feed-forward width at 24 channels. The sparse model selects two eight-channel experts and always runs a shared eight-channel branch. It pays extra for routing and stores four expert matrices per projection.

```sh
dense='{"compute":"fp32","model":{"hidden":24}}'
moe='{"compute":"fp32","audit":true,"model":{"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
./hemax plan "{\"training\":$moe}"
./hemax compare .pjrt "{\"baseline\":$dense,\"candidate\":$moe,\"trial\":{\"steps\":8,\"seeds\":[31,17,37]}}"
```

Inspect each pair’s `loss_delta` and update times. A negative delta favors the sparse model on the held-out batch. For a byte-level trial on local data, follow [the two-file example](PJRT.md#train-a-mixture-of-experts-on-two-files). To vary the balancing penalty alone, use [the paired routing experiment](../README.md#quickstart).

## Set the routing policy

| Field in `model.variants` | Behavior |
| --- | --- |
| `moe_experts` | Number of experts in each routed layer. Zero selects the dense decoder and requires all other MoE fields to be zero. |
| `moe_top_k` | Number of distinct experts per token, from 1 through `moe_experts`. |
| `moe_shared_hidden` | Width of a separate SwiGLU branch added to every routed token. Zero omits it. |
| `moe_dense_layers` | Number of leading dense layers. Leave at least one routed layer. Use unrolled or rematerialized layers for mixed stacks. |

`model.hidden` sets the width of each expert and of any leading dense layer. Router weights have shape `[experts, width]`. Expert weights have shape `[experts, out, in]`. Scanning stacks a leading layer dimension. AdamW updates the whole bank, so a weight can change through momentum or weight decay even when no token selects that expert. With Hyperball, the router uses Adam and each expert projection keeps its own Frobenius norm.

The [default router](../model/snowball.blood) chooses the largest logits with lower expert IDs winning ties. Top-1 uses the selected sigmoid directly so the router can learn. For larger K the selected sigmoid weights are divided by their sum plus 1e-9. Backpropagation treats the IDs as fixed and differentiates both the selected gates and the chosen experts. The combine sum and the scatter-add of repeated expert gradients use FP32.

Enable `audit` in the recipe to expose `model.layers.N.mlp.routes` and `model.layers.N.mlp.counts` on the forward-only `score` graph. N is the zero-based layer number including any dense prefix. Routes have shape `[batch, length, k]`. Counts include every position that executed the block, even ones with zero loss weight. They sum to `batch × length × k` per routed layer. Hemax reports the final validation histograms under `runs[].expert_counts` in train mode. To inspect each training batch, [save route archives](TRAINING.md#observe-expert-routing). Inspect these histograms across batches to find unused experts.

## What the checks establish

Run `./hemax probe native-check .pjrt` after `blood build hemax.main --release -o hemax` to exercise top-1, top-2, tie breaking and counts in Blood. The [optional comparison environment](../integrations/levanter/VALIDATION.md) adds independent tests.

[The tests](../integrations/levanter/test_moe.py) compare a complete one-layer model with its attention output zeroed against a float64 NumPy calculation that evaluates **all** experts. They check top-1 and top-2 routes, counts, loss and finite differences for every router, expert and embedding entry. Other checks exercise shared branches, tied logits, scanned layers, microbatch accumulation, expert norms and partitioning of the width across two logical CPU devices.

## Group expert rows

For small projections the decoder gathers the selected weights. Once `tokens × k × width × hidden` reaches 1,048,576 elements per projection it [groups rows by expert](../model/snowball.blood) instead. Each row carries its original slot so the sum still follows top-k order. The [grouped dot](../core/grouped.blood) processes at most 32 consecutive rows from the same expert at once. The reverse pass recomputes the hidden activations and adds each tile’s weight gradients into an FP32 bank. This bounds storage for expanded activations by `tokens × k × (width + hidden)` and removes the expansion of expert weights per token.

The tile cursor runs sequentially in a StableHLO loop. Measure it on your device before choosing a large workload. On CUDA and TPU plugins, set `training.ragged_experts: true` to lower grouped expert projections to OpenXLA's native `chlo.ragged_dot` composite instead of the 32-row loop. On CUDA, Hemax automatically enables OpenXLA's cuDNN and Triton `ragged_dot` fusion flags (`xla_gpu_experimental_use_ragged_dot_fusion` and `xla_gpu_experimental_triton_ragged_dot`), compacts local expert rows to remove dummy padding groups on expert-parallel stages, and emits BF16 `wgrad` outputs followed by FP32 widening so fused grouped-GEMM kernels handle all forward, `dgrad`, and `wgrad` projections without dense 3D expansion. `ragged_experts` requires no C++/CUDA compilation or `--allow-ffi`, supports single-device, data-parallel, FSDP, 2D `(data, expert)` meshes, and expert-parallel pipeline stages, and matches `grouped_dot` and `experts.cu` numerically. On 8×H100 15.7B DeepSeek-V2-Lite (4 stages × 2 EP, `shard_head: true`, `batch=64, microbatches=32, length=2048`), zero-FFI `ragged_experts` reaches **3,829.8 ms/step (34.2k tok/s, 37.48 GiB Stage-4 peak)**, beating `experts.cu` FFI (4,721.9 ms/step, 27.8k tok/s, 38.64 GiB Stage-4 peak) by 23.3% with 1.16 GiB lower Stage-4 peak memory. CPU PJRT rejects `ragged_experts`.

`grouped_swiglu` accepts sorted local expert IDs and output-first weights. The caller handles cross-device dispatch and the final mix. The optional `./hemax emit expert-bank '{}'` graph contains the complete block and gradients for input, scales and three banks. Pass `{"gather":true}` for the small reference calculation.

The `balance` setting adds a training penalty for uneven routing. No token is dropped to meet a capacity limit. The [optional expert-parallel comparison](../integrations/levanter/EXPERTS.md) explores capacity limits and other transports.

### Time the local expert bank

Build `hemax` as above and install NumPy. The [comparison](../benchmarks/experts/compare.py) runs 2,048 tokens with 64 experts and six selections per token. It checks the output and five gradients against an independent FP32 calculation for normal, skewed and heavily concentrated loads. In the third case 58 idle experts must have exactly zero gradients. The native check separately exercises groups of 1, 31, 32, 33 and 97 rows.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/experts/compare.py --bf16 --gather
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 python benchmarks/experts/compare.py --bf16 --cuda --gather --torch
```

Use `--pjrt-dir DIR` for an alternative plugin directory. The optional `--torch` comparison requires PyTorch with `torch._grouped_mm` and its gradient. The CPU control works with 2.9.1. For the CUDA control use a matching CUDA build on Hopper or newer with BF16 and widths divisible by 16. Omit `--gather` before increasing the dimensions. That implementation can exceed device memory.

Times include stable sorting, local dispatch, all three projections, restoration of the original slot order, the weighted sum and backward pass. Routes and scaling factors are inputs. These one-device measurements exclude router selection, compilation and host transfers. Both paths synchronize after every sample and return FP32 gradients. PyTorch runs eagerly and retains activations. The portable grouped loop recomputes hidden activations in backward. The optional CUDA implementation retains them. The two GPU memory counters report allocator-specific peaks.

To include routing, attention, the loss and AdamW, time a full BF16 update in Hemax. Review the first update separately and check that the final validation counts sum to 1,024 for each of the two layers. On GPU use `train-cuda`.

```sh
./hemax train .pjrt benchmarks/experts/train.json
```

### Use the CUDA projection kernels

[experts.cu](../examples/kernels/experts.cu) assigns each output tile to one thread block. BF16 projections with both widths at least 128 and divisible by 64 use 64×64 tiles and four stages of asynchronous copies. Other projections use 32×32 tiles. The BF16 path uses tensor cores with FP32 accumulation. The FP32 path uses full-precision multiply-adds. A block that spans multiple experts processes each segment separately. The weight gradient reduces all rows for one expert before rounding. No route counts move to the host.

After the [CUDA setup](TRAINING.md#measure-gpu-performance), set `include` to the [XLA header directory](FFI.md#register-a-kernel-through-pjrt). On H100 with CUDA 13, build the library, review it and authorize it explicitly.

```sh
./scripts/checks/check_kernels.sh --check-spills "$include" experts
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_90 --shared -Xcompiler=-fPIC \
  -I"$include" examples/kernels/experts.cu -o .pjrt/experts.so
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 python benchmarks/experts/compare.py \
  --cuda --bf16 --library .pjrt/experts.so --torch
python benchmarks/experts/bindings.py .pjrt/experts.so benchmarks/experts/train.json > .pjrt/linked.json
CUDA_VISIBLE_DEVICES=0 ./hemax train-cuda .pjrt .pjrt/linked.json --allow-ffi
```

The recipe helper sets `training.linked_experts` and binds `expert_expand` for the gate and up projections, `expert_contract` for the down projection and their two `_vjp` functions. The benchmark’s `--library` option loads that library to run native code. Use trusted files only. A single-device or partitioned training run still uses the built-in validation graph. On data-parallel, FSDP, and 2D `(data, expert)` meshes, [the expert FFI wrapper](../core/expert_ffi.blood) shards sorted rows per device inside `sdy.manual_computation` and reduces bank gradients across batch replicas to match dense projections. For peak H100 throughput, `experts.cu` reaches 23.96 ms/step (683.7k tok/s) on 1×H100 and 20.02 ms/step (3.27M tok/s) on 8×H100 versus 41.01 ms/step and 28.47 ms/step for zero-FFI `ragged_experts`. Pipeline stages use either `ragged_experts` or the linked projections in both forward and backward passes.

### Use grouped GEMM on Hopper

The optional `HEMAX_CUTLASS` build generates expert pointers, strides and row counts on the GPU. It uses SM90a grouped GEMM for BF16 projections with both widths divisible by eight and up to 256 experts per owner. The assignment count and the second dimension of each result must both fit the 65,535-block grid limit. Other shapes and FP32 use the original kernels. Leave out the flag to keep the default build free of CUTLASS.

#### Reproduce the build

The following commands pin the compiler and headers used on Linux x86-64 with Python 3.12, GCC 13.3, CUDA 13.0 and H100s. The `jaxlib` wheel supplies XLA FFI headers only. Neither Python nor JAX runs inside the kernel. Use the same CUDA PJRT setup as above. Building for `sm_90a` targets Hopper. Rebuild for your hardware before moving to another architecture.

```sh
deps="$PWD/.pjrt/hopper-build"
uv pip install --no-deps --target "$deps" \
  nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 \
  nvidia-cuda-runtime==13.0.96 nvidia-cuda-cccl==13.0.85 \
  nvidia-cutlass==4.2.0.0 jaxlib==0.11.1
cu="$deps/nvidia/cu13"
cutlass="$deps/cutlass_library/source"
"$cu/bin/nvcc" -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_90a -DHEMAX_CUTLASS \
  -I"$cutlass/include" -I"$cutlass/tools/util/include" --shared -Xcompiler=-fPIC \
  -I"$cu/include" -I"$cu/include/cccl" -I"$deps/jaxlib/include" -L"$cu/lib" \
  examples/kernels/experts.cu -o .pjrt/hopper.so
```

#### Check both projections and their gradients

Run the random, skewed and idle-owner cases first. The second command checks exact group sizes around 32, 64, 128 and 192 rows with an empty expert on each device. The comparison checks the output and all five gradients against NumPy and requires exact zeros for every idle bank gradient.

```sh
export CUDA_VISIBLE_DEVICES=0,1 OPENBLAS_NUM_THREADS=1
python benchmarks/experts/compare.py --bf16 --cuda --library .pjrt/hopper.so \
  --expert-parallel 2 --tokens 130 --width 192 --hidden 128 --samples 2
python benchmarks/experts/compare.py --bf16 --cuda --library .pjrt/hopper.so \
  --expert-parallel 2 --tokens 2048 --width 192 --hidden 128 --load boundaries --samples 2
```

Use `.pjrt/hopper.so` in place of `.pjrt/experts.so` in the timing commands. For unsupported hardware, use the default build.

#### Memory and CUDA Graphs

The handler uses [stream-ordered CUDA allocations](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__MEMORY__POOLS.html) for descriptors and CUTLASS workspace. It queues each release after the product on the same PJRT stream. This requires CUDA memory pool support and device memory outside PJRT’s allocator. Monitor total GPU memory alongside PJRT’s reported peak. Tight preallocation can leave too little room for scratch.

During stream capture, `cudaMallocAsync` and `cudaFreeAsync` create graph-owned allocation and free nodes. [CUDA restricts these graphs](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html) to one live instantiation and disallows cloning. The handler does not advertise command buffer compatibility. Successful ordinary execution does not establish capture or replay safety. Keep the default kernels for workloads that require graph replay until you can verify capture, repeated execution, numerical agreement and memory use with the exact driver and plugin.

### Split a bank between two owners

The [stage mesh](../model/expert_mesh.blood) divides the leading axis of each expert bank equally. With 64 experts, rank zero holds experts 0–31 and rank one holds 32–63. Each owner sees the sorted assignments, rebases their IDs to its own bank and computes only its contiguous segment. For an even number of tokens, [all-gather and reduce-scatter](../core/expert_exchange.blood) exchange one FP32 row per token in each direction. Each owner expands the top-k slots locally, weights its own outputs and combines them before exchanging token rows. Keeping the permutation and its inverse lets both passes gather rows. This also avoids atomic scatter additions to BF16 buffers. An odd token count uses replicated activation rows and a sum. Bank gradients remain on their owners. Activations crossing a pipeline boundary are replicated within a pair.

This scheme sends the full token batch to both owners even under balanced load. Measure both elapsed time and peak memory. A heavily skewed router can leave one owner idle. Repeat the CUDA test with `--tokens 65 --k 3` to cover the odd-row path.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/experts/compare.py --bf16 --expert-parallel 2
CUDA_VISIBLE_DEVICES=0,1 OPENBLAS_NUM_THREADS=1 python benchmarks/experts/compare.py \
  --bf16 --expert-parallel 2 --cuda --library .pjrt/experts.so
python integrations/levanter/check_deepseek_stages.py --pjrt-dir .pjrt --compute bf16 --expert-parallel 2
```

The first two commands include sorting and exchange in the timing. The third uses CPU PJRT to compare the logits, routes and full backward pass of four small DeepSeek stages with one unpartitioned update. That check requires NumPy and `ml_dtypes`.

### Time a full-width bank without a host copy of every gradient

After checking the same library on smaller random inputs, use [the resident-input benchmark](../benchmarks/experts/speed.py). A separate device program initializes a deterministic batch with 2,048 tokens, width 2,048, expert width 1,408, 64 experts and six selected per token. The timed executable receives ordinary input buffers. It performs routing by supplied IDs, all three projections and the full pullback. Use `--tokens 4096` to double the token count, `--load skew` to pin half the selections to a few experts, or `--load starve` to leave one owner idle.

```sh
CUDA_VISIBLE_DEVICES=0,1 python benchmarks/experts/speed.py --cuda --library .pjrt/experts.so
CUDA_VISIBLE_DEVICES=0,1 python benchmarks/experts/speed.py --cuda --library .pjrt/experts.so --tokens 4096
```

Read `median_ms` as elapsed time for the entire expert block on the device pair. The per-device useful FLOP rate counts nine matrix products, excludes padding and assumes an equal division of useful work. `resident_io_bytes` counts the arguments and returned arrays on one device. `peak_above_io_bytes` subtracts that figure from the PJRT allocator high-water mark on each device. The difference includes casts, activation storage and compiler temporaries tracked by PJRT. The default CUDA handler uses no global device workspace. The optional Hopper build uses CUDA's stream-ordered allocator for scratch, outside PJRT's memory metrics. Measure total device memory separately when comparing these builds. A lane of the output and input gradient is checked after timing. Keep using the random-input comparison for numerical validation.

Use [the eager grouped-mm control](../benchmarks/experts/torch_pair.py) to time the same two-device task in PyTorch. It gathers the input tokens and IDs, sorts the rows selected by the local experts and combines the assignment outputs with reduce-scatter. Both collectives are differentiated. Each sample uses the slower rank's elapsed time. CUDA timing includes the synchronization required to select a dynamic number of local rows. By default the PyTorch control exchanges BF16 slots. Add `--exchange tokens` to gather the scale factors, combine the slots locally and exchange FP32 token outputs as in Blood. The compiled graph may also fuse casts and collectives.

```sh
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  benchmarks/experts/torch_pair.py --cuda
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
  benchmarks/experts/torch_pair.py --cuda --synthetic --tokens 4096
```

Without `--synthetic`, both ranks check all outputs against the smaller NumPy fixture used by `compare.py`. With `--synthetic`, shapes and values match `speed.py`. Both modes accept `--load skew` or `--load starve`. The PyTorch GPU memory metric measures allocated tensor bytes. PJRT reports its own allocator peak.
