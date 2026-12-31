Start from [the native workflow](docs/VALIDATION.md). The [Blood workspace](workspace.blood) has five packages. `core/` owns pure tensor operations, transformations and StableHLO lowering. `pjrt/` owns the PJRT runtime and C FFI bindings. `model/` owns the pure decoder, optimizer and trial validation. `rill/` runs experiments. `cli/` supplies the Erythro CLI and probes. See [the source map](rill/README.md#follow-an-update).

Run `blood guide`, `blood guide std` or `blood guide list` for language and library help. Inspect a definition with `blood show Tensor.along`. The optional `python tools/query.py --symbol Tensor.along --callers 3` gives a compact signature and callers.

Run `blood check` and `blood test` after edits. Both sync disk changes. Add compiler regressions to Blood `*_tests.blood` and prefer seeded tests for shape families. Keep independent numerical checks at the boundary they exercise. See [where to test a change](docs/VALIDATION.md#where-to-test-a-change).

Rebuild with `blood build erythro.main --release -o erythro` and `blood build rill.main --release -o rill/run`. Run `./rill/run plan rill/examples/moe.json` offline or `./scripts/checks/check_native.sh .pjrt` for the full [CPU workflow](docs/PJRT.md). Keep the native build and training path independent of Python, JAX, Grug and Levanter.

For [optional reference checks](integrations/levanter/README.md), run Python drivers from the workspace root with the `integrations/levanter/` path prefix. See [validation](integrations/levanter/VALIDATION.md) and [agent comparisons](integrations/levanter/AGENTBENCH.md). Run `python -m unittest discover -s integrations/levanter` with the documented JAX CPU environment. The independent graph tool tests live under `tools/`.
