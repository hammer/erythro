# Reproduce the Marin comparisons

These are small CPU experiments. They use synthetic inputs and models initialized by Levanter. No pretrained checkpoint, cluster or service credentials are needed. Install Git, uv, Clang and [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28). The Linux x86-64 release archive used here has SHA-256 `6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b`. Keep its standard library next to the compiler.

## Set up a clean checkout

Run the following in Bash from an empty directory. The [experimental revision](https://github.com/hammer/hemax/tree/b5bd928c2f52b9bf1381da447cd0b6f248e2d747) includes the diagnostic controls. Omit the Hemax checkout line to test a newer revision. The variable `drivers` selects the scripts at the repository root in the historical checkout or in `integrations/levanter` today. Run all comparisons from the Hemax root.

```sh
git clone https://github.com/hammer/hemax.git
git -C hemax checkout --detach b5bd928c2f52b9bf1381da447cd0b6f248e2d747
git init -q marin
git -C marin fetch --depth=1 https://github.com/marin-community/marin.git a9e370a0e9b5387d62db5ef94c296e5eff354b26
git -C marin checkout --detach FETCH_HEAD
export MARIN="$PWD/marin"
cd hemax
drivers=.
if [[ -d integrations/levanter ]]; then drivers=integrations/levanter; fi

blood --version
blood check
blood lint
blood test
blood test --engine native
if [[ -f cli/package.blood ]] && grep -q 'name: "hemax"' cli/package.blood; then
  blood build hemax.main --release -o hemax
else
  blood build erythro.main --release -o erythro
fi

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r "$drivers/marin-requirements.txt"
export PYTHONPATH="$MARIN:$(printf '%s:' "$MARIN"/lib/*/src)"
export JAX_PLATFORMS=cpu
unset XLA_FLAGS JAX_NUM_CPU_DEVICES
run=(uv run --no-project --python .venv/bin/python python)
"${run[@]}" -m unittest discover -s "$drivers" -p test_core.py -v
```

The additional [Python packages](marin-requirements.txt) let the comparison drivers import Marin directly from source. They pin the packages needed here, including Equinox 0.13.2, JMP 0.0.4 and Optax 0.2.6. The [smaller runtime](requirements.txt) suffices for the standalone examples. Both use JAX and jaxlib 0.11.1. The test VM ran Python 3.12.3 and Clang 18.1.3 on an AMD EPYC 9554P. Transitive packages and CPU instructions may vary.

## Compare against Marin

Run in the same shell. The first three drivers check the model, individual workloads and the partitioned program. The precision, mixed and trajectory drivers also report nonzero differences.

```sh
"${run[@]}" "$drivers/decoder.py"
"${run[@]}" "$drivers/comparisons.py"
JAX_NUM_CPU_DEVICES=4 "${run[@]}" "$drivers/mesh.py"
"${run[@]}" "$drivers/precision.py" --start 1000 --count 512
"${run[@]}" "$drivers/precision.py" --start 1000 --count 512 --softmax bf16
"${run[@]}" "$drivers/mixed.py" --start 2000 --count 128
for program in step step-bf16 step-upcast; do
  "${run[@]}" "$drivers/trajectory.py" "$program"
done
```

Read the JSON lines. Each record counts elements with a nonzero numerical difference (`different`) and those outside the comparison threshold (`outside`). For FP32 the threshold is `1e-5 + 1e-5 × abs(reference)` per element. For BF16 arrays the comparison counts exact differences. Gradients of FP32 master weights are FP32 even under BF16 computation. The mixed-precision report also gives the per-model relative L2 error of all flattened gradients. It fails on nonfinite results, missing keys, shape or dtype mismatches and mask errors. Numerical disagreement is a reported outcome. The repeated-K/V and high-margin controls in [comparisons.py](comparisons.py) deliberately expose differences.

In [trajectory.py](trajectory.py), use the eight `fresh` records per setting for medians. The `stress` record is a deliberately selected failure from the single-step test. At update 26, `change_relative_l2` divides the L2 distance between parameter vectors by the length of the native update from initialization. `parameter_relative_l2` uses the length of the final native parameter vector instead. Both use the same numerator. `loss_relative_l2` uses the last 20 pre-update losses.

## Isolate the source of disagreement

```sh
for variant in unrolled centered both; do
  "${run[@]}" "$drivers/mixed.py" --start 2000 --count 128 --reference "$variant"
done
```

These variants only change the JAX comparison. `unrolled` runs the same Levanter blocks in sequence via `unstacked()`. `centered` keeps Levanter's activations and replaces the whole loss head with explicit FP32 matrix multiplication and centered cross-entropy. `both` combines the changes. Only the default `native` run measures agreement with the original implementation.

## Time the small update separately

Run on an otherwise idle machine. Use fresh processes and alternate compilation order. The [timer](timing.py) checks all 64 outputs before collecting hot samples.

```sh
for order in blood,jax jax,blood blood,jax jax,blood; do
  "${run[@]}" "$drivers/timing.py" --order "$order"
done
```

Inspect the [measurement design and limits](RESULTS.md#timing) before interpreting the numbers. The scripts print results to standard output and do not upload them.
