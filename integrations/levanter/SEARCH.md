# Compare architecture decisions

A useful speedup gets the same promising candidates to the next stage sooner. [Issue #9](https://github.com/hammer/erythro/issues/9) tracks end-to-end trials. [Belay setup](BELAY.md#install) pins the reference code and dependencies. Run the commands in Bash from the Erythro repository root. Run `blood build erythro.main --release -o erythro` again after editing Blood.

## Check the harness

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
for engine in jax erythro; do
    .venv/bin/python integrations/levanter/architecture.py --engine "$engine" --overlap --validation-batches 4 \
        --candidate base= --candidate 'deeper=--layers 3 --rope half --kv-heads 1 --attn-output-gate' \
        -- --tiny --batch 16 --steps 4 --warmup 1 --compute fp32 --scan-layers \
        --link-loss --link-attention --link-embedding >"tiny-$engine.log"
done
.venv/bin/python integrations/levanter/rankings.py tiny-{jax,erythro}.log
unset JAX_PLATFORMS JAX_NUM_CPU_DEVICES
```

Each invocation runs **one** trainer. Each candidate starts from its own Grug initialization with a common seed. The same batches train every candidate in order. Erythro converts the final weights back to Grug. Both use the same Grug scorer without the training z-loss. The tiny example uses synthetic tokens to check the mechanics. Run `.venv/bin/python integrations/levanter/check_search.py` in the eight-device CPU environment to compare a reused executable against a fresh one with the same new initialization and three validation batches.

## Try six edits on a public code sample

Use [one idle GPU host](BELAY.md#set-up-one-h100-host) with the same checkout on each run. The example uses eight H100s. Run the processes sequentially. Allow one process to finish before the next one allocates GPU memory.

```sh
set -e
run_search() {
    local engine=$1 seed=$2 trial=$3
    .venv/bin/python integrations/levanter/architecture.py --engine "$engine" --levanter "$BELAY/lib/levanter" \
        --overlap --validation-batches 8 --candidate base= --candidate 'deep=--layers 8' \
        --candidate 'half=--rope half' --candidate 'narrow=--hidden 1024' \
        --candidate 'kv1=--kv-heads 1' --candidate 'gate=--attn-output-gate' \
        -- --seed "$seed" --fresh --batch 16 --length 512 --steps 24 \
        --attention gpu_fa4_cute --scan-layers --link-attention --link-loss \
        --link-embedding --vocab-tile 2048 >"$seed-$engine-$trial.log"
}
for seed in 17 31; do
    run_search erythro "$seed" 1
    run_search jax "$seed" 1
    run_search jax "$seed" 2
    run_search erythro "$seed" 2
    .venv/bin/python integrations/levanter/rankings.py "$seed"-{jax,erythro}-{1,2}.log
done
```

[The runner](architecture.py) fits a 16,384-entry byte BPE vocabulary on Levanter’s Python sources in `src`. It shuffles files for training and reserves `tests` for validation. It takes the first nonoverlapping batches from the held-out stream and averages their batch losses equally. Scores, masks and segment IDs depend on the source revision. Use a clean pinned checkout. Headers and APIs may repeat between files. Larger models also do more work per token. This proxy measures a search workflow. The [release comparison](BELAY.md#what-would-qualify-as-a-belay-comparison) needs separate data and compute controls.

For the [original short sweep](https://github.com/hammer/erythro/issues/9#issuecomment-8239667783), omit `--overlap --validation-batches 8`. This uses serial compilation and a single held-out batch. With `--overlap`, the initializer, trainer and scorer can compile concurrently. Scorer and trainer tracing stays ordered because library initialization can race. The shared interval appears once in `prepare`. The separate `init` field is null in this mode.

Add `--strict-training` before the `--` separator for a second set of logs. This disables XLA excess precision for the training executable while keeping initialization and scoring fixed. Run the comparison separately for each policy. Include a production Grug control, since changing arithmetic can alter its answers too.

### Repeat initialization without paying for compilation again

Add `--extra-init-seed 17 --extra-init-seed 37 --extra-init-seed 59 --extra-init-seed 83` before `--` when the base seed is 31. The first trial uses 31 for initialization and training order. Each additional trial uses an independent initializer key and fresh optimizer state. Every trial trains on the same resident batches. The trainer, scorer, initializer and weight conversion code are reused. Changing the base seed can change which documents enter the training sample as well as their order.

To isolate order, add `--shuffle-batches 11 --shuffle-batches 37` before `--`. The runner crosses the original order and two permutations with **every** initialization. Each trial resets weights and optimizer state. It reuses the same compiled programs, training batches and held-out examples. The shuffle changes whole optimizer batches, preserving packing, masks, microbatches and within-batch order. Each log records the exact permutations. The runner rejects duplicate permutations.

Run `.venv/bin/python integrations/levanter/rankings.py --by-initialization jax.log erythro.log`. The top-level comparison uses each candidate’s mean loss. The per-initialization comparisons average over batch orders. When shuffling, `by_order` reports the mean over initializations and each individual trial within that order. Keep the original and shuffled orders in one invocation so the comparison can verify the same trial design for every candidate. The first trial pays for compilation. The later times describe additional initializations of an unchanged architecture. Use separate processes to estimate variation at a fixed seed.

## Hand a trained state back to Grug

Use [AdamSegment](segment.py) when an experiment needs to resume a dense AdamW run in the pinned Grug trainer. Create it with the matching compiled Blood executable, Belay options and native state. Give it a nonempty list of resident Grug batches. It returns a new Grug state with the same tree and shardings, plus the last loss, learning rate and gradient norm. Treat incoming buffers as donated. Keep the recipe, optimizer and mesh fixed across the switch. This path assumes the pinned AdamW counter layout and static query scaling.

To import the adapter in your own script, add the integration directory to the Belay environment for that process. Start a Python session with `PYTHONPATH="$PWD/integrations/levanter:$PYTHONPATH" .venv/bin/python`. The snippet assumes you have already prepared the executable, options, state and batches.

```python
from segment import AdamSegment

advance = AdamSegment(step, options, state)
state, metrics = advance(state, batches)
```

[The runnable example](check_segment.py) compares eight native updates against three Grug updates, three Erythro updates and two more Grug updates. It checks parameters, both moments, schedule state and counters before and after resuming. It exercises both unrolled and scanned FP32 decoders.

```sh
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python integrations/levanter/check_segment.py
```

Resuming preserves the trajectory that Erythro actually followed. To measure whether Grug would have chosen the same design, train a separate Grug control from the original initialization.

## Read the comparison

- The clock starts before constructing a candidate. It includes initialization, compilation, placement of state, all training updates, conversion back to Grug and validation. It ends at the host loss. Imports, the Blood build, tokenization, shared batch staging and the input fingerprint are outside it. Charge for those separately when comparing source edits. Keep candidate order fixed to charge first-use setup to the same design.
- [The comparison tool](rankings.py) checks order, seed, step count, model, input fingerprint and recorded recipe. New logs declare the expected candidate count, so even two equally truncated runs fail. Verify process exits and check the expected count manually for older logs. Keep one timing policy per comparison. Use fresh logs from one checkout.
- Lower loss wins. Within each trainer, a pair is unresolved if the observed ranges overlap. When either trainer is uncertain, the pair is counted once as unresolved. Disjoint ranges in opposite orders count as a reversal. Possible winners have a minimum no worse than the smallest maximum. These are descriptive ranges. They are very narrow with few repeats. `repeated: false` means at least one trainer has only a single observation.
- `worst_grug_loss_missed` reports the largest Grug loss penalty from only checking the top K Erythro choices, across all pairings of runs at a seed. A zero means the shortlist kept a Grug winner in every observed pairing. Exact ties at the cutoff stay in the shortlist.
- `confirmation_replay` estimates what a two-stage search would have cost at each K. It adds the Erythro screen to the measured Grug times for just the selected designs. The break-even screen time is the time Grug spent on discarded designs. Both ranges cover all process pairings. These are accounting estimates. A new process may pay startup costs that a late candidate avoided. Use the overall means for the decision, since only the first trial pays for compilation.
- Replicate across seeds and orders. Report how often a shortlist contains Grug’s winner alongside time, memory and failures. Confirm finalists in Grug before discarding nearby alternatives.

## How stable are the rankings?

The [architecture experiment](#try-six-edits-on-a-public-code-sample) trains six small models on Levanter source code. It scores each on held-out test files. In the [first sweep](https://github.com/hammer/erythro/issues/9#issuecomment-8239667783) Erythro and Grug agreed on all 15 pairwise choices. With [a different seed](https://github.com/hammer/erythro/issues/9#issuecomment-8239881206) they agreed on nine. Grug preferred the attention output gate. Erythro narrowly preferred the base model. The two sweeps each took about 56 seconds per trainer on eight H100s. Repeating Grug changed two rankings even at fixed seed. Carry several finalists into confirmation runs.

**Replicate before ranking.** [Reusing one executable across five initializations](https://github.com/hammer/erythro/issues/2#issuecomment-8240231686) let both trainers test six designs, 30 trials in all, in about 39 seconds each. The extra initializations added less than four seconds because each run used only 24 updates. Both trainers put the gate first on mean loss. Use [batch shuffling](#repeat-initialization-without-paying-for-compilation-again) to vary training order while keeping the same examples and initial weights.

[The AdamW bridge](#hand-a-trained-state-back-to-grug) also lets Grug continue an Erythro trajectory. An independent Grug run is still needed to assess the effect of changing trainers.
