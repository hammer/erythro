# Levanter, Belay and optional reference checks

This directory preserves the experiments behind [the Levanter port](https://github.com/marin-community/marin-logbooks/issues/230). Use it to compare a Blood program against a second implementation, investigate a discrepancy, or reproduce a Marin workload. To build and train with Blood alone, follow [the native guide](../../README.md).

## Choose a comparison

Run commands from the **repository root**. Python entry points, dependency files and tests for these comparisons live together here. The dependency files build on each other, so install just the environment named in the relevant guide.

| Question | Guide | Extra dependencies |
| --- | --- | --- |
| Do uploaded arrays and gradients survive execution? | [Numerical checks](#optional-python-host-without-jax) | Python, NumPy and a CPU plugin |
| Does a decoder update match a second host? | [JAX validation](VALIDATION.md) and [array tests](ARRAYS.md) | Pinned JAX CPU environment |
| What matched the original Levanter workloads? | [Results](RESULTS.md) and [reproduction](REPRODUCE.md) | Pinned Marin checkout and dependencies |
| Does an architecture edit transfer to Grug? | [Architecture search](SEARCH.md), [Belay](BELAY.md) and [variants](VARIANTS.md) | Grug, data and hardware specified in each guide |
| How do the distributed kernels behave? | [Expert parallelism](EXPERTS.md) and [MXFP8](MXFP8.md) | Per-test reference environments |
| Do expert gradients use the saved NVFP4 operands? | [Mixed-precision replay](NVFP4.md) | NumPy for scalar checks, optional Grug and Blackwell GPU checks |
| Can an agent make the same edit in both systems? | [Paired edit tasks](AGENTBENCH.md) | JAX environment and a separate workspace for each edit |

The comparison harness can submit a Blood graph through [JAX](host.py) or use the [MLIR linker](linker.py) to insert kernels compiled with JAX. The native Erythro and Rill entry points go directly to [PJRT](../../docs/PJRT.md). Their release binaries do not import this directory.

Keep the reference checks independent. Two hosts can agree on the same wrong graph. Use separate mathematical expectations, gradients and [matched training runs](SEARCH.md#how-stable-are-the-rankings) before relying on an architecture ranking.

## Cross-check through jaxlib

[The comparison](check_native.py) independently reproduces Blood's random streams and runs the same Blood graphs through the jaxlib host. With the [core environment](VALIDATION.md#install-the-jax-cpu-environment) active, run

```sh
JAX_PLATFORMS=cpu python integrations/levanter/check_native.py --pjrt-dir .pjrt
```

It compares three losses and exact expert counts across dense, donated MoE, scanned and microbatched MoE, BF16 and local-byte trials. Both hosts use Blood's graph, so keep independent mathematical tests for the model itself.

## Optional Python host without JAX

For numerical comparisons, [direct.py](direct.py) starts one [Blood process](../../cli/arrays.blood) per trusted graph and streams contiguous NumPy arrays through its pipes. Results return to host memory after every call. For timing or device-resident training, use Rill. Install Python 3.12 and uv to run the comparison.

```sh
uv venv --python 3.12 .venv-pjrt
uv pip install --python .venv-pjrt/bin/python -r integrations/levanter/pjrt-requirements.txt
source .venv-pjrt/bin/activate
blood check && blood build erythro.main --release -o erythro
./scripts/pjrt/build_native.sh .pjrt
plugin=$PWD/.pjrt/pjrt_cpu.so
python integrations/levanter/check_direct.py --pjrt-plugin "$plugin"
```

Use `with Executable(spec, plugin) as program:` to close the worker when the comparison ends.

[check_direct.py](check_direct.py) runs three donated updates per recipe, including a layer scan with microbatching and a BF16 expert model. It also runs an eight-partition MoE, checks a split recurrence and its derivatives, and tests types, shapes, routing, scoring, compiler errors and the absence of Marin and JAX imports. To compare every training and scoring output against single-device jaxlib, run the same check in the [core environment](VALIDATION.md#install-the-jax-cpu-environment).

```sh
JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_direct.py --pjrt-plugin "$plugin" --compare-jax
```

### Compare a dense model and an MoE from Python

Both recipes spend 24 hidden channels per token in their feed-forward branches. In the sparse model, two selected experts each contribute eight channels and a shared branch adds eight more. Routing adds compute and the total parameter counts differ. The small byte sample exercises training and reproducible evaluation. Use a larger, separately curated validation set before ranking models.

```sh
dense='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":24}}'
moe='{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
python integrations/levanter/verify.py --pjrt-plugin "$plugin" --through sweep \
  --control "$dense" --config "$moe" --steps 24 --files rill/model/llama.blood core/trace.blood
```

The [validator](VALIDATION.md) checks the two graphs, runs numerical tests on the chosen runtime and compares three paired seeds. Both runtimes use the same tests. To time jaxlib separately, repeat with `.venv/bin/python` and omit `--pjrt-plugin "$plugin"`. Alternate execution order, compare input hashes and report both cold-start and steady-state costs. The last JSON line gives candidate loss minus control loss. For a single model with no preceding checks, pass `--pjrt-plugin "$plugin"` directly to [standalone.py](standalone.py).
