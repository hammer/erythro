"""Time one backend from a dense Belay edit through a held-out Levanter score."""

import argparse
import hashlib
import json
import shlex
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import jmp
import numpy as np
from tokenizers import ByteLevelBPETokenizer

import belay
from host import Runtime
from segment import ResidentStep, state_projection


def documents(directory):
    return [f.read_text() for f in sorted(directory.rglob("*.py")) if f.stat().st_size]


def corpus(root, vocab, seed):
    """Learn one vocabulary on library sources. Reserve the tests for scoring."""
    train = documents(root / "src")
    valid = documents(root / "tests")
    if not train or not valid:
        raise ValueError("expected a Levanter checkout with src/ and tests/")
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        train, vocab_size=vocab, special_tokens=["<|endoftext|>"], show_progress=False
    )

    def encode(texts):
        ids = []
        for row in tokenizer.encode_batch(texts):
            ids.extend(row.ids)
            ids.append(0)
        return np.array(ids, dtype=np.int32)

    np.random.default_rng(seed).shuffle(train)
    return encode(train), encode(valid)


def batches(options, mesh, source, validation_batches):
    count = options.steps + validation_batches
    if source is None:
        data = belay.synthetic_batches(
            argparse.Namespace(**(vars(options) | dict(steps=count, fresh=True))),
            belay.dense_recipe(options, mesh)[0],
            mesh,
            0,
        )
        return list(data)
    train, valid = source
    size = options.batch * options.length
    if len(train) < options.steps * size or len(valid) < size * validation_batches:
        raise ValueError(
            f"insufficient distinct tokens, have {len(train)} train and {len(valid)} held out"
        )
    rows = train[: options.steps * size].reshape(
        options.steps, options.batch, options.length
    )
    test = valid[: size * validation_batches].reshape(
        validation_batches, options.batch, options.length
    )
    return [belay.batch_on_mesh(belay.example(row, 0), mesh) for row in [*rows, *test]]


def training_orders(steps, shuffle_seeds):
    """Keep the training examples fixed while varying optimizer update order."""
    orders = {"original": list(range(steps))}
    for seed in shuffle_seeds:
        order = np.random.default_rng(seed).permutation(steps).tolist()
        if str(seed) in orders or order in orders.values():
            raise ValueError(f"seed {seed} repeats a training batch order")
        orders[str(seed)] = order
    return orders


def run_candidate(
    engine,
    options,
    mesh,
    data,
    *,
    overlap=False,
    strict_training=False,
    extra_seeds=(),
    shuffle_seeds=(),
):
    """Run an independent donated trainer with identical initialization and scoring."""
    if (
        options.runtime_scale
        or options.audit
        or options.replay
        or options.profile
        or options.resume
        or options.save
        or options.compile_only
        or options.edit
        or options.train_cache
        or options.eval_cache
        or options.wandb_offline
    ):
        raise ValueError(
            "the independent runner requires a static candidate and its own data"
        )
    orders = training_orders(options.steps, shuffle_seeds)
    seeds = [options.seed, *extra_seeds]
    start = perf_counter()
    m, config, optimizer_config = belay.dense_recipe(options, mesh)
    dtype = jnp.bfloat16 if options.compute == "bf16" else jnp.float32
    policy = (
        belay.windows.WindowPolicy if options.reference_window_bounds else jmp.Policy
    )
    mp = policy(jnp.float32, dtype, dtype)
    opt = (
        belay.hyperball.reference(optimizer_config, belay.STEPS, mesh)
        if options.optimizer == "muonh"
        else optimizer_config.build(belay.STEPS)
    )

    def init_key(seed):
        return jax.random.split(jax.random.PRNGKey(seed), 2)[1]

    key = init_key(options.seed)
    initialize = jax.jit(
        lambda k: belay.train.initial_state(m, optimizer=opt, mp=mp, key=k)
    )

    @jax.jit
    def evaluate(params, batch):
        return mp.cast_to_compute(params).next_token_loss(
            batch.tokens, batch.loss_weight, mask=batch.attn_mask, logsumexp_weight=None
        )

    first = data[0]

    def compile_step(state):
        if engine == "jax":
            leaves, tree = jax.tree.flatten(state)
            return belay.compile_grug(
                opt,
                mp,
                options.microbatches,
                tree,
                leaves,
                first,
                False,
                strict=strict_training,
            )[0]
        return belay.compile_erythro(
            config,
            Runtime(backend=jax.default_backend()),
            mesh,
            options.attention,
            strict=strict_training,
        )[0]

    def init_model():
        with jax.set_mesh(mesh):
            return jax.block_until_ready(initialize(key))

    if overlap:
        # Trace shapes once. Each worker needs its own explicit JAX mesh context.
        shapes = jax.eval_shape(initialize, key)

        with ThreadPoolExecutor(max_workers=2) as pool:
            init_job = pool.submit(init_model)
            # Trace the scorer on this thread before tracing the trainer. Concurrent
            # first-use in einops can race its lazy JAX backend registration.
            score = evaluate.lower(shapes.params, data[-1])
            score_job = pool.submit(score.compile)
            step = compile_step(shapes)
            state = init_job.result()
            score_fn = score_job.result()
        initialized = start
    else:
        state = init_model()
        initialized = perf_counter()
        step = compile_step(state)
        score_fn = evaluate

    if engine == "erythro":
        scan = options.scan_layers
        resident = ResidentStep(step, options.microbatches)
        names, restore = state_projection(state.params, scan)
        project = jax.jit(lambda s: belay.named_state(s, scan))
        memory = belay.footprint(step.compiled.get_compiled_memory_stats())
    else:
        memory = belay.footprint(step.memory_analysis())

    def trial(state, seed, order, start, initialized):
        train_batches = [data[index] for index in orders[order]]
        if engine == "jax":
            leaves, tree = jax.tree.flatten(state)
            prepared = perf_counter()
            for batch in train_batches:
                leaves, metrics, _ = step(leaves, batch)
            jax.block_until_ready((leaves, metrics))
            trained = perf_counter()
            model = tree.unflatten(leaves).params
        else:
            # The mapping only aliases initial buffers that are not needed after donation.
            params = state.params
            weights = project(state)
            args = resident.place(weights, train_batches[0])
            jax.block_until_ready(args)
            prepared = perf_counter()
            result = resident.run(args, train_batches)
            jax.block_until_ready(result)
            trained = perf_counter()
            # Shape-only primal avoids retaining a donated buffer during transposition.
            model = restore(params, {name: result[name] for name in names})
        jax.block_until_ready(model)
        converted = perf_counter()

        scores = [score_fn(model, batch) for batch in data[options.steps :]]
        losses = [float(value) for value in scores]
        score = float(np.mean(losses))
        end = perf_counter()
        if not np.isfinite(score):
            raise ArithmeticError(score)
        return dict(
            seed=seed,
            order=order,
            loss=score,
            validation_losses=losses,
            init=initialized - start,
            prepare=prepared - initialized,
            train=trained - prepared,
            convert=converted - trained,
            validate=end - converted,
            elapsed=end - start,
        )

    trials = []
    for order in orders:
        for seed in seeds:
            if trials:
                begin = perf_counter()
                state = jax.block_until_ready(initialize(init_key(seed)))
                initialized = perf_counter()
            else:
                begin = start
            trials.append(trial(state, seed, order, begin, initialized))
            del state
    if overlap:
        trials[0]["init"] = None

    def total(field):
        return sum(t[field] for t in trials)

    return dict(
        engine=engine,
        model=config["model"],
        seed=options.seed,
        steps=options.steps,
        loss=total("loss") / len(trials),
        trials=trials,
        recipe=dict(
            config=config,
            strict_training=strict_training,
            initialization_seeds=seeds,
            training_orders=orders,
            jax_version=jax.__version__,
            attention=options.attention,
            reference_window_bounds=options.reference_window_bounds,
            device=jax.devices()[0].device_kind,
        ),
        overlap=overlap,
        init=None if overlap else total("init"),
        prepare=total("prepare"),
        train=total("train"),
        convert=total("convert"),
        validate=total("validate"),
        elapsed=perf_counter() - start,
        bytes_per_device=memory["bytes"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--overlap",
        action="store_true",
        help="prepare the model, training step and validation executable concurrently",
    )
    p.add_argument(
        "--validation-batches",
        type=int,
        default=1,
        help="score this many nonoverlapping validation batches with equal weight",
    )
    p.add_argument(
        "--strict-training",
        action="store_true",
        help="disable XLA excess precision in the trainer only",
    )
    p.add_argument(
        "--extra-init-seed",
        action="append",
        type=int,
        default=[],
        help="reuse each executable on a fresh initialization and unchanged data, repeatable",
    )
    p.add_argument(
        "--shuffle-batches",
        type=int,
        action="append",
        default=[],
        metavar="SEED",
        help="repeat all initializations on a permutation of the same training batches",
    )
    p.add_argument("--engine", choices=("jax", "erythro"), required=True)
    p.add_argument(
        "--levanter",
        type=Path,
        help="pinned lib/levanter directory for the source-code proxy",
    )
    p.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="repeat NAME=flags for each architecture",
    )
    p.add_argument("flags", nargs=argparse.REMAINDER)
    args = p.parse_args()
    common = args.flags[1:] if args.flags[:1] == ["--"] else args.flags
    base = belay.parse_args(common)
    if args.validation_batches < 1:
        p.error("--validation-batches must be positive")
    if len(set([base.seed, *args.extra_init_seed])) != 1 + len(args.extra_init_seed):
        p.error("initialization seeds must be distinct")
    if base.tiny and args.levanter:
        p.error("use full vocabulary with --levanter")
    source = corpus(args.levanter, 16384, base.seed) if args.levanter else None
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        data = jax.block_until_ready(
            batches(base, mesh, source, args.validation_batches)
        )
        fingerprint = hashlib.sha256()
        for batch in data:
            for value in belay.batch_inputs(batch, 1).values():
                fingerprint.update(np.asarray(value).tobytes())
        seen = set()
        for candidate in args.candidate:
            name, sep, changes = candidate.partition("=")
            if not sep or not name or name in seen:
                raise ValueError("expected distinct NAME=flags entries")
            seen.add(name)
            options = belay.parse_args(common + shlex.split(changes))
            if any(
                getattr(options, k) != getattr(base, k)
                for k in (
                    "steps",
                    "tiny",
                    "length",
                    "seed",
                    "batch",
                    "compute",
                    "microbatches",
                    "attention",
                )
            ):
                raise ValueError(
                    "all candidates must use the same data, precision and kernel policy"
                )
            row = run_candidate(
                args.engine,
                options,
                mesh,
                data,
                overlap=args.overlap,
                strict_training=args.strict_training,
                extra_seeds=args.extra_init_seed,
                shuffle_seeds=args.shuffle_batches,
            )
            print(
                json.dumps(
                    dict(
                        candidate=name,
                        candidate_count=len(args.candidate),
                        data_hash=fingerprint.hexdigest(),
                        **row,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
