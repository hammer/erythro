# Measure the microbatch load-balancing objective

Use Rill to test how a load-balancing penalty changes training. The optional PithTrain comparison measures the loss and gradient in isolation. For the cost of a coding agent’s work, see the [ATE experiment](../ate).

## Test the effect on training

From the workspace root on Linux x86-64, use [Blood 0.0.28 and the CPU plugin](../../docs/PJRT.md). This experiment runs without Python.

```sh
./scripts/pjrt/build_native.sh .pjrt
blood build rill.main --release -o rill/run
./rill/run compare .pjrt benchmarks/balance/code.json
```

Use `compare-cuda` for a single NVIDIA GPU with the [CUDA plugin](../../docs/PLUGINS.md#nvidia). The [paired recipe](code.json) switches the balance coefficient from zero to 0.01, holding the rest of training fixed. This uses the first 12,288 bytes of `rill/model/llama.blood` for training and 256 bytes of `core/scan.blood` for scoring. Pin the repository revision when comparing results. No external downloads are needed after installation.

For each seed and routed layer, divide the largest final expert count by that layer's mean count. A value of 1 indicates equal load. Average those ratios across layers and seeds. Check held-out loss separately. The counts include all 256 positions. The loss covers the 252 next-token targets after row ends are masked. This is a small integration experiment on related source files. The held-out sample is too small to choose a production coefficient.

## Compare the operation with PithTrain

[The driver](compare.py) reads `pithtrain/modules/load_balance.py` directly from the [PithTrain commit pinned by ATE-Bench](https://github.com/mlc-ai/pith-train/blob/23db1829a2e55596a5347a94e53a770721e79539/pithtrain/modules/load_balance.py#L26-L56). It verifies the source digest before loading that one unmodified module. Each observation starts two separate processes, one with [PyTorch autograd](pith.py) and one with [Rill's native Blood/PJRT probe](../../rill/balance_probe.blood). Both use FP32. The loss coefficient is 1.

Use the Rill binary and plugin from the first two commands above. The comparison driver and PithTrain worker also need Python with NumPy and PyTorch. The CPU smoke test used NumPy 2.3.5 and PyTorch 2.9.1+cpu. A local PithTrain checkout needs the pinned Git object, so a shallow checkout of main may need a fetch. On a remote worker you can instead pass the pinned `load_balance.py` file as `--pith`. The driver verifies the same SHA-256 in either case.

```sh
git clone https://github.com/mlc-ai/pith-train.git ../pith-train
python benchmarks/balance/compare.py --pith ../pith-train --pjrt-dir .pjrt
python benchmarks/balance/compare.py --pith ../pith-train --pjrt-dir .pjrt --compile
python benchmarks/balance/compare.py --pith ../pith-train --pjrt-dir .pjrt --scatter --logits --joint
```

- By default both programs consume identical probabilities and fixed expert IDs. Add `--logits` to include softmax and compute derivatives with respect to the logits. Top-k *selection* and the expert MLPs are outside both measurements.
- PithTrain runs eagerly by default. Also report `--compile` when comparing compiled execution. This requires `torch.compile(fullgraph=True)` with a separate autograd call and enables dynamic output shape tracing for the pinned implementation's `bincount`. A compiler failure stops the run. The full PithTrain model compiles larger regions than this isolated loss.
- Use `--scatter` to measure [3110943](https://github.com/mlc-ai/pith-train/blob/3110943ec2366365fd8d7a73f3b15ecc075b4374/pithtrain/modules/load_balance.py), which removes a GPU synchronization in counting. For the strongest control, include softmax and use `--joint` to compile the loss and derivative together with `torch.func.grad_and_value`. This changes how the harness executes the unmodified PithTrain function. The standalone Rill probe uses HIGHEST dot precision. Training recipes can select other precisions.
- On CUDA, replace `--joint` with `--replay` to capture this joint implementation into a CUDA graph on a side stream. This needs `--scatter --cuda`. The wrapper warms the joint function three times and captures it once before timing replay. The capture cost is part of `first_ns`. Both inputs and outputs now keep fixed addresses across calls for PithTrain. Rill still dispatches through PJRT with fresh outputs. The driver reads the loss and gradient after a real replay. This is an additional optimized control, independent of the training framework's default execution mode.
- The CPU experiment restricts both children to the same logical core. To run on NVIDIA hardware, install the [CUDA PJRT plugin](../../docs/PLUGINS.md#nvidia), use a CUDA build of PyTorch, set `CUDA_VISIBLE_DEVICES` to one device and add `--cuda`. For a bundled CUDA runtime, follow the [shell setup](../../rill/README.md#measure-gpu-performance) before running the driver. Both workers wait for every dispatch before issuing the next call.

## Interpret the JSON

For each of three seeds, generate random logits and a skewed case that boosts the first k experts. Vary the dimensions with `--tokens 256 --experts 64 --k 4`. The driver records the hash of the exact input bytes shared by the two processes and alternates launch order. PithTrain uses its native int64 indices and Rill uses int32. Both consume the same ID values. Each process returns the first loss and the full first gradient to the driver for comparison with a double-precision formula. A mismatch stops the comparison.

- `median_us` is the median across pairs of each worker's median time per synchronized forward and backward call. Each of seven samples sums 100 calls after ten warm-ups. Inputs stay resident. Results are discarded between calls. This excludes data generation, file I/O, host transfers, initialization and graph compilation.
- `records` contains raw nanosecond samples, upload and download times, and per-process wall time including imports, file I/O, warm-up and repeats. Rill reports graph tracing and PJRT compilation separately. The PithTrain wrapper time only creates the callable. PyTorch's lazy compilation, if enabled, occurs in `first_ns`. Compiler caches may already be warm.
- Compare both input distributions and report which execution mode was used. Neither this isolated operation nor its process startup measures training throughput, time to convergence or agent efficiency.
