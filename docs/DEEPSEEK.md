# Run a DeepSeek-V2-Lite experiment

Start with [the two-layer example](../examples/recipes/deepseek-tiny.json). It runs a dense block and a routed block on synthetic examples and checks held-out loss before and after four updates. Use this path to catch shape, label, gradient and restart mistakes before paying for GPUs.

From the workspace root, after [installing Blood and the CPU plugin](PJRT.md), run

```sh
blood build hemax.main --release -o hemax
./hemax train .pjrt examples/recipes/deepseek-tiny.json
./hemax plan examples/recipes/deepseek-v2-lite.json
```

The last command traces the [full model](../examples/recipes/deepseek-v2-lite.json) without allocating device buffers. It counts 15,706,484,224 parameters, including 14,394,851,328 in routed experts. The FP32 weights and Adam state alone need **175.5 GiB** in a single replica. Allow additional space for gradients, activations, workspaces and compilation. Microbatching reduces activation memory but keeps all parameters resident. For a full run, see [staged DeepSeek training](PIPELINE.md) for the device layout and launch commands.

## What the recipe implements

Hemax follows the [DeepSeek-V2-Lite configuration](https://github.com/mlc-ai/pith-train/blob/23db182/examples/pretrain_language_model/deepseek-v2-lite/config.json) and [decoder](https://github.com/mlc-ai/pith-train/blob/23db182/pithtrain/models/deepseek_v2_lite.py) from PithTrain at `23db182`. The [ATE-Bench training settings](https://github.com/mlc-ai/ate-bench/blob/8589465/challenges/new-features/differential-transformer/patches/pith-train.patch) specify 64 updates at a constant learning rate of 0.0001. Each update processes 1,024 sequences of 2,048 tokens. The [routing workload](https://github.com/mlc-ai/ate-bench/blob/8589465/challenges/operate-and-profile/collect-routing-trace/patches/pith-train.patch) instead uses four updates at 0.000001 from released weights. Both require real data. The checked-in examples default to **random initialization and synthetic data**.

- **Attention.** Each of 16 heads uses 128 plain query/key channels, 64 rotary channels and 128 value channels. A rank-512 latent feeds the keys and values. All heads share the rotary key. [Hemax's implementation](../model/deepseek.blood) applies YaRN with factor 40 and equal magnitude coefficients, and scales the dot product by `1 / sqrt(192)` as in the pinned decoder. Check this scale before comparing against other inference code.
- **Experts.** The first layer has a dense SwiGLU of width 10,944. The next 26 layers each combine two shared experts with six of 64 routed experts of width 1,408. The router takes an FP32 softmax across **all** experts and uses the selected probabilities directly. The [route archive](TRAINING.md#observe-expert-routing) renormalizes those six probabilities to sum to one. To inspect the scales used for training, enable both `audit` and `trace_routes` on a reduced graph and inspect its `.raw_gates` outputs. Match IDs and weights together when comparing implementations. PithTrain allows unsorted top-k and exact ties may resolve differently.
- **Objective.** Hemax scores all 2,048 positions against next-token labels, including the last position in each row. It adds the [load-balancing gradient](https://github.com/mlc-ai/pith-train/blob/23db182/pithtrain/modules/load_balance.py) averaged by sequence and summed across routed layers. The coefficient is 0.01 in the ATE workloads. Reported loss is plain cross-entropy, so matching loss alone cannot establish a correct balancing gradient.
- **Initialization.** Named random streams use standard deviation 0.02, reduced by `sqrt(2 × layers)` on residual projections. Different frameworks draw random weights in different orders. Use the same checkpoint for a matched comparison.

## Prepare local DCLM data

Use local [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) tokenizer files and DCLM shards whose JSON records contain a `text` field. You can pack `.txt`, `.jsonl`, `.jsonl.zst`, `.jsonl.gz` or `.parquet` corpora directly in Blood with [`hemax prepare`](TRAINING.md#train-on-a-real-text-corpus) (zero Python), or use the optional Python [packer](../scripts/train/prepare_dclm.py) below. It never fetches data or loads remote model code. In a separate Python 3.12 environment run

```sh
python -m pip install numpy==2.3.5 transformers==4.57.3 tokenizers==0.22.2 zstandard==0.25.0
python scripts/train/check_dclm.py
python scripts/train/prepare_dclm.py --tokenizer ~/weights --data ~/data --out ~/dclm \
    --batch 1024 --length 2048 --steps 64
```

Choose a fresh output directory. The packer reads sorted paths in order, keeps complete documents, uses the tokenizer's default special tokens and appends EOS as in the [PithTrain writer](https://github.com/mlc-ai/pith-train/blob/23db182/pithtrain/tasks/build_tokenized_corpus.py). It writes two consecutive NumPy arrays per file, little-endian uint32 token IDs followed by cumulative uint64 document ends. The [native reader](../model/dclm.blood) reads the first array. Sequence boundaries follow fixed-length rows, so a row may cross a document boundary. The final label of each row is the first input of the next.

Set `trial.files` on a copy of the full recipe to the absolute paths of `train.bin` and `validation.bin`, in that order. The training prefix needs `steps × batch × length + 1` tokens, or 134,217,729 at full size. Validation needs `batch × length + 1`, or 2,097,153. The tiny vocabulary of 64 cannot accept DeepSeek token IDs.

To replay another trainer’s exact sample order, set `trial.row_order` to a file of little-endian uint32 row IDs with no header. The list must be a permutation of 0 through N−1 with at least `steps × batch` entries, up to 16,777,216. Hemax reads all N rows plus one extra token and consumes the requested prefix of the permutation. Each row still gets its last target from the original stream. Validation stays in file order. Omit this setting to read both streams sequentially.

For a single packed training shard, convert PithTrain’s `indices.npy` with NumPy before launching Hemax.

```python
import numpy as np

rows = np.load("indices.npy", allow_pickle=False)
assert rows.ndim == 1 and np.array_equal(np.sort(rows), np.arange(len(rows)))
rows.astype("<u4").tofile("order.u32")
```


The packer uses subsequent documents for validation, excludes exact training documents and rejects duplicate aligned rows across splits. It saves output hashes in `manifest.json`. Screen for near-duplicates separately. A single contiguous validation batch can be unrepresentative. PithTrain can reorder documents during tokenization and shuffle sequences at runtime. Freeze the actual token batches, including the look-ahead labels, for comparisons that require identical examples.

## Start from weights or resume optimizer state

Set `trial.initial_weights` to a local directory containing `model.safetensors` or `model.safetensors.index.json` and its shards. Use one seed. Hemax [checks names, shapes, byte ranges and dtypes](../model/safetensors.blood) against the recipe, assembles the expert banks and starts Adam with zero moments and step zero. F32, BF16 and F16 are accepted. Verify model settings in the source configuration yourself. Identically shaped weights can use different rotary settings.

For a Hugging Face export, set top-level `export_hf` to a fresh directory (and optionally `export_tokenizer` to copy the matching `tokenizer.json`). It receives FP32 `model.safetensors` and `config.json`, which can be passed directly to `./hemax generate` / `./hemax generate-cuda --weights DIR` for KV-cached decoding. For an exact restart use the native [checkpoint and resume options](TRAINING.md#a-reproducible-edit) with the same data, initialization, backend and training schedule. Only a native checkpoint preserves the optimizer state and step.

## Verify an edit

The independent CPU checks use NumPy, ml_dtypes and PyTorch. The interoperability check also needs Transformers 4.57.3 and safetensors. With the release binary built and the CPU plugin installed, run

```sh
python integrations/levanter/check_deepseek.py --pjrt-dir .pjrt
python integrations/levanter/check_deepseek_hf.py --pjrt-dir .pjrt
python integrations/levanter/check_deepseek_stages.py --pjrt-dir .pjrt --compute bf16 --expert-parallel 2
python integrations/levanter/check_stage_adam.py --pjrt-dir .pjrt --expert-parallel 2
```

The first check compares forward values, route choices, gradients and the first update against a separate PyTorch implementation. It also compares uninterrupted and resumed checkpoints byte for byte. The second loads a local export into Transformers, checks logits and loss, then tests resharding and rejection of changed or missing parameters. The last two compare staged gradients and a clipped Adam update against Hemax's single-program path.

These reduced tests can miss failures at long context, skewed expert loads or full vocabulary size. Inspect routing decisions before attributing a gradient difference to an arithmetic kernel. Check small gradients individually when comparing Adam updates. Values near the optimizer epsilon can produce visible parameter differences even when the global gradient error is small. A full comparison also needs the same tokens, weights, optimizer, hardware and measured end-to-end time.
