This Blood workspace has four packages. See [the workspace manifest](workspace.blood).
Run `blood guide` for syntax/laws, `blood guide std` for typed stdlib signatures, and `blood guide list` for all topics.
Run `blood check` and `blood test` after edits (both auto-sync disk).

Put compiler regressions in Blood `*_tests.blood` files when the failure can be observed at validation, tracing, differentiation, or lowering. Prefer seeded Blood tests for shape families. Keep independent numerical references and runtime integration tests at the boundary they exercise. See [validation](VALIDATION.md#where-to-test-a-change).

For a signature and its first few callers, use `python query.py --symbol Tensor.along --callers 3`. Read the definition with `blood show Tensor.along`.
Use `python verify.py --through graph` to check, test, rebuild and inspect a graph. Add `--config` with the JSON you intend to train. Raw graph queries and standalone runs need a current `blood build --release`.
Run `python verify.py` for CPU numerics and a short training run. Replay a failing generated case with `python test_properties.py --seed SEED --cases 1`. See [VALIDATION.md](VALIDATION.md) for paired runs and [AGENTBENCH.md](AGENTBENCH.md) for agent comparisons.

For Python-free CPU trials, follow [PJRT.md](PJRT.md) and run `./erythro native-check .pjrt` before `./erythro native .pjrt`. For the optional JAX-free Python sweep, pass `--pjrt-plugin` to `verify.py`. See [MOE.md](MOE.md) for decoder recipes and [EXPERTS.md](EXPERTS.md) for the separate distributed block.

For Rill training workflows, start with the [source map](rill/README.md#follow-an-update). `core/` owns tensors, transformations and PJRT. `rill/model/` owns the decoder and optimizer. The root package supplies the Erythro CLI and `rill/` orchestrates experiments. Run `blood build rill.main --release -o rill/run` after edits.
