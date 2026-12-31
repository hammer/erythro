"""Compare Blood with the donated Grug train step from marin_belay_v1_recipe."""

import argparse
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax
import wandb
from experiments.grug.fast_track import launch, train
from fray.device_flops import device_flops_for_jax_device
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.callbacks._metrics import compute_instant_throughput
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample, causal_example_on_host
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.optim.config import AdamConfig
from levanter.schedule import BatchSchedule

import hyperball
import windows
from audit import audit_step, restore_adam
from belay_profile import profile_pair
from belay_state import evaluation, load_pair, save_pair
from host import Executable, Runtime, compile_artifact, emit, load_module
from packed import link_kernels

STEPS = 720
BATCH = 128
VANILLA_VARIANTS = dict(
    sublayer_gated_norm=False,
    embed_gated_norm=False,
    final_gated_norm=False,
    rope_global_layers=True,
    rope_full_head=True,
    attn_xsa=False,
    attn_output_gate=False,
    qk_norm=True,
)


def vanilla():
    """Construct the dense model before shrinking dimensions for tests."""
    base = launch._h100_ladder_model(launch._h100_ladder_rung("d512"), dense=True)
    return dataclasses.replace(
        base,
        global_every=1,
        sconv=False,
        **VANILLA_VARIANTS,
        qk_mult=1.0,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=2,
    )


def configure_variants(model, options):
    """Apply dense architecture edits to Grug before initializing weights."""
    kv_heads = (
        model.num_heads
        if options.mla_latent
        else options.kv_heads or model.num_kv_heads
    )
    if options.local_kv_heads and kv_heads % options.local_kv_heads:
        raise ValueError("Local KV heads must divide stored KV heads")
    if model.num_heads % kv_heads:
        raise ValueError("KV heads must divide the number of query heads")
    return dataclasses.replace(
        model,
        num_kv_heads=kv_heads,
        global_kv_heads=kv_heads,
        local_kv_heads=options.local_kv_heads or kv_heads,
        sliding_window=options.sliding_window or model.sliding_window,
        global_every=(options.global_every or 4) if options.sliding_window else 1,
        intermediate_dim=options.hidden or model.intermediate_dim,
        attn_xsa=options.attn_xsa,
        attn_output_gate=options.attn_output_gate,
        qk_norm=options.qk_norm and options.mla_norm is None,
        mla=options.mla_latent is not None,
        mla_kv_latent_dim=options.mla_latent or model.mla_kv_latent_dim,
        mla_key_offset=options.mla_key_offset,
        mla_q_norm=options.mla_norm == "query",
        mla_k_norm=options.mla_norm == "key",
        rope_global_layers=options.rope in ("full", "half"),
        rope_full_head=options.rope not in ("half", "local-half"),
        embed_gated_norm=options.embed_gated_norm,
        sublayer_gated_norm=options.sublayer_gated_norm,
        final_gated_norm=options.final_gated_norm,
        attn_res=options.attn_res_blocks is not None,
        attn_res_num_blocks=options.attn_res_blocks or model.attn_res_num_blocks,
        sconv=bool(options.sconv_sites),
        sconv_sites=tuple(options.sconv_sites) or model.sconv_sites,
        sconv_kernel=options.sconv_kernel or model.sconv_kernel,
    )


def variant_fields(model):
    """Serialize architecture changes for Blood and the paired checkpoint."""
    variants = {
        key: getattr(model, key)
        for key, default in VANILLA_VARIANTS.items()
        if getattr(model, key) != default
    }
    if model.global_every > 1:
        variants.update(
            sliding_window=model.sliding_window,
            global_every=model.global_every,
            local_kv_heads=model.local_kv_heads,
        )
    if model.mla:
        variants.update(
            mla_latent=model.mla_kv_latent_dim,
            mla_key_offset=model.mla_key_offset,
            mla_q_norm=model.mla_q_norm,
            mla_k_norm=model.mla_k_norm,
        )
    if model.attn_res:
        variants["attn_res_blocks"] = model.attn_res_num_blocks
    if model.sconv:
        variants["sconv_kernel"] = model.sconv_kernel
        for site in model.sconv_sites:
            variants[f"sconv_{site}"] = True
    return {"variants": variants} if variants else {}


def named(model, scan_layers):
    """Convert input-first stacked dense Grug matrices to output-first weights."""
    result = {}

    def put(path, weight, layer=None, transpose=False):
        if isinstance(weight, optax.MaskedNode):
            return
        value = weight if layer is None else weight[layer]
        result[f"{path}.weight"] = value.swapaxes(-1, -2) if transpose else value

    put("model.embed_tokens", model.token_embed)
    put("model.embed_norm", model.embed_norm.weight)
    put("lm_head", model.output_proj, transpose=True)
    put("model.norm", model.final_norm.weight)
    if model.config.attn_res:
        put("model.attn_res_query_final", model.attn_res_query_final)
    for site in ("embed_gated_norm", "final_gated_norm"):
        norm = getattr(model, site)
        if norm is not None:
            put(f"model.{site}.w_down", norm.w_down, transpose=True)
            put(f"model.{site}.w_up", norm.w_up, transpose=True)
    layers = model.stacked_blocks.stacked
    indices = [slice(None)] if scan_layers else range(model.config.num_layers)
    for i in indices:
        path = "model.layers" if scan_layers else f"model.layers.{i}"
        put(f"{path}.input_layernorm", layers.rms_attn.weight, i)
        put(f"{path}.post_attention_layernorm", layers.rms_mlp.weight, i)
        if model.config.attn_res:
            put(f"{path}.attn_res_query_attn", layers.attn_res_query_attn, i)
            put(f"{path}.attn_res_query_mlp", layers.attn_res_query_mlp, i)
        for site in ("attn_gated_norm", "mlp_gated_norm"):
            norm = getattr(layers, site)
            if norm is not None:
                put(f"{path}.{site}.w_down", norm.w_down, i, transpose=True)
                put(f"{path}.{site}.w_up", norm.w_up, i, transpose=True)
        if layers.attn.sconv_k is not None:
            put(f"{path}.self_attn.sconv_k", layers.attn.sconv_k.weight, i)
        for site in ("sconv_attn", "sconv_mlp"):
            conv = getattr(layers, site)
            if conv is not None:
                put(f"{path}.{site}", conv.weight, i)
        if layers.attn.attn_gate is not None:
            put(f"{path}.self_attn.attn_gate", layers.attn.attn_gate, i, transpose=True)
        projections = ("q", "k", "v", "o")
        if model.config.mla:
            projections = ("q", "dkv", "uk", "uv", "o")
            put(
                f"{path}.self_attn.kv_latent_norm", layers.attn.kv_latent_norm.weight, i
            )
        for key in projections:
            put(
                f"{path}.self_attn.{key}_proj",
                getattr(layers.attn, "w_" + key),
                i,
                transpose=True,
            )
        for key in ("gate", "up", "down"):
            put(
                f"{path}.mlp.{key}_proj",
                getattr(layers.mlp, "w_" + key),
                i,
                transpose=True,
            )
    return result


def as_grug_model(template, state, scan_layers):
    """Populate writable parameter views, then restore the native evaluation sharding."""
    host = jax.tree.map(lambda x: np.empty(x.shape, x.dtype), template)
    targets = named(host, scan_layers)
    if sum(x.size for x in targets.values()) != sum(
        x.size for x in jax.tree.leaves(host)
    ):
        raise ValueError("parameter mapping does not cover the evaluation model")
    for name, view in targets.items():
        np.copyto(view, np.asarray(state[name]), casting="no")
    return jax.tree.map(
        lambda value, ref: jax.device_put(value, ref.sharding), host, template
    )


def unpack(state, scan_layers):
    """Copy via host to give each donated implementation independent storage."""
    return named_state(jax.device_get(state), scan_layers)


def named_state(state, scan_layers):
    """Project Grug parameters and optimizer state into dense Blood ports."""
    opt = state.opt_state.inner_state
    result = named(state.params, scan_layers)
    moments = (
        hyperball.moments(opt)
        if isinstance(opt, optax.PartitionState)
        else (("mu", opt[1].mu), ("nu", opt[1].nu))
    )
    for name, bank in moments:
        result.update({f"{name}/{k}": v for k, v in named(bank, scan_layers).items()})
    result["step"] = state.step.astype(np.float32)
    return result


def example(tokens, eos):
    rows = [causal_example_on_host(row, eos_id=eos) for row in tokens]
    return {
        "tokens": tokens,
        "weights": np.stack([row.loss_weight for row in rows]),
        "segments": np.stack([row.attn_mask.segment_ids[0] for row in rows]),
    }


def batch_on_mesh(batch, mesh):
    layout = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
    arrays = jax.device_put(batch, layout)
    return GrugLmExample(
        tokens=arrays["tokens"],
        loss_weight=arrays["weights"],
        attn_mask=AttentionMask.causal().with_segment_ids(arrays["segments"]),
    )


def synthetic_batches(options, model, mesh, offset):
    """Generate new packed examples or cycle four resident batches for timing."""
    rng = np.random.default_rng(options.seed + 1)
    resident = []
    for i in range(offset + options.steps):
        if not options.fresh and i >= 4:
            if i >= offset:
                yield resident[i % 4]
            continue
        tokens = rng.integers(
            1, model.vocab_size, size=(options.batch, model.max_seq_len), dtype=np.int32
        )
        tokens[:, 1] = tokens[:, 0]
        tokens[:, model.max_seq_len // 2] = 0
        native = batch_on_mesh(example(tokens, 0), mesh)
        if not options.fresh:
            resident.append(native)
        if i >= offset:
            yield native


def cached_batches(options, model, mesh, offset):
    """Stream a prebuilt, in-region flat cache using the release's own loader."""
    component = DatasetComponent(
        source=None,
        cache_dir=options.train_cache,
        format=TextLmDatasetFormat(),
        tags=["train"],
        flat_cache=True,
    )
    data = LmDataConfig(
        tokenizer=options.tokenizer,
        vocab_size=model.vocab_size,
        cache_dir=None,
        components={"train": component},
        train_weights={"train": 1.0},
        auto_build_caches=False,
    )
    schedule = BatchSchedule(options.batch)
    data_key, _ = jax.random.split(jax.random.PRNGKey(options.seed))
    dataset = train.build_train_dataset(
        data, max_seq_len=model.max_seq_len, batch_schedule=schedule, key=data_key
    )
    loader = train.build_train_loader(dataset, batch_schedule=schedule, mesh=mesh)
    yield from loader.iter_from_step(offset)


def batch_inputs(batch, microbatches):
    """Use the same next-token weights and segment ids on both paths."""
    segments, _ = batch.attn_mask.segment_ids
    values = {
        "tokens": batch.tokens,
        "weights": batch.loss_weight,
        "segments": segments,
    }
    if microbatches == 1:
        return values
    return {
        k: jax.lax.reshape(
            v,
            (microbatches, v.shape[0] // microbatches, v.shape[1]),
            out_sharding=NamedSharding(v.sharding.mesh, P(None, *v.sharding.spec)),
        )
        for k, v in values.items()
    }


def place_batch(batch, microbatches, ports, blood):
    inputs = batch_inputs(batch, microbatches)
    buffers = []
    for name, value in inputs.items():
        slot = ports[name]
        blood.inputs[slot].check(value)
        buffers.append((slot, jax.device_put(value, blood.input_layouts[slot])))
    return buffers


def report(**fields):
    print(json.dumps(fields, sort_keys=True), flush=True)


def offline_metrics(root, experiment, offset, durations, samples, flops, peak_total):
    """Write a local W&B run after timing. Only sampled updates have loss values."""
    root.mkdir(parents=True, exist_ok=True)
    shape = experiment["model"]
    with wandb.init(
        mode="offline",
        project="erythro-belay",
        dir=str(root),
        config=experiment,
        save_code=False,
        settings=wandb.Settings(disable_git=True, x_disable_stats=True),
    ) as run:
        for i, pair in enumerate(zip(*durations.values(), strict=True), start=offset):
            metrics = samples.get(i, {}).copy()
            for name, elapsed in zip(durations, pair, strict=True):
                speed = compute_instant_throughput(
                    shape["batch"], elapsed, shape["length"], flops, peak_total
                )
                metrics[f"{name}/step_ms"] = elapsed * 1000
                metrics[f"{name}/tokens_per_second"] = speed.tokens_per_second
                if speed.mfu is not None:
                    metrics[f"{name}/mfu_percent"] = speed.mfu
            run.log(metrics, step=i)


def footprint(stats):
    totals = {
        k: int(getattr(stats, k + "_size_in_bytes"))
        for k in ("argument", "output", "alias", "temp")
    }
    totals["bytes"] = (
        totals["argument"] + totals["output"] - totals["alias"] + totals["temp"]
    )
    return totals


def compare(reference, actual, baseline=None):
    result = {}
    if reference.keys() != actual.keys():
        raise ValueError(reference.keys() ^ actual.keys())
    for group in ("params", "mu", "nu"):
        sq = ref = observed_sq = worst = change = 0.0
        where = ""
        for key, expected in reference.items():
            kind = key.split("/", 1)[0] if key.startswith(("mu/", "nu/")) else "params"
            if key == "step" or kind != group:
                continue
            observed = actual[key]
            if observed.shape != expected.shape or observed.dtype != expected.dtype:
                raise ValueError(f"shape or dtype mismatch at {key}")
            diff = observed - expected
            high = float(np.max(np.abs(diff)))
            if not np.isfinite(high):
                raise ArithmeticError(key)
            if high > worst:
                worst, where = high, key
            sq += float(np.sum(diff * diff, dtype=np.float64))
            ref += float(np.sum(expected * expected, dtype=np.float64))
            observed_sq += float(np.sum(observed * observed, dtype=np.float64))
            if baseline is not None:
                delta = expected - baseline[key]
                change += float(np.sum(delta * delta, dtype=np.float64))
        result[group] = dict(
            max_abs=worst,
            leaf=where,
            reference_l2=ref**0.5,
            observed_l2=observed_sq**0.5,
            difference_l2=sq**0.5,
            relative_l2=(sq / max(ref, 1e-30)) ** 0.5,
        )
        if baseline is not None:
            result[group]["relative_to_update"] = (
                (sq / change) ** 0.5 if change else None
            )
    np.testing.assert_array_equal(reference["step"], actual["step"])
    return result


def compile_erythro(config, runtime, mesh, backend, *, strict=False):
    start = perf_counter()
    blob = emit("train", json.dumps(config))
    emitted = perf_counter()
    if (
        config.get("linked_attention")
        or config.get("linked_loss")
        or config.get("linked_embedding")
    ):
        spec = link_kernels(json.loads(blob), config, backend, mesh)
        lowered = perf_counter()
        blood = load_module(spec, runtime, strict=strict)
    else:
        lowered = emitted
        blood = compile_artifact(blob, runtime=runtime, strict=strict)
    end = perf_counter()
    report(
        impl="erythro",
        emit=emitted - start,
        link=lowered - emitted,
        lower=lowered - start,
        compile=end - lowered,
        memory=footprint(blood.compiled.get_compiled_memory_stats()),
    )
    return blood, end - start


@dataclasses.dataclass(frozen=True)
class ScaledCompute:
    """Inject a scalar into Grug's compute copy, outside Adam's parameter tree."""

    policy: jmp.Policy
    scale: jax.Array

    def cast_to_compute(self, params):
        return self.with_scale(self.policy.cast_to_compute(params))

    def with_scale(self, model):
        values = jax.sharding.reshard(
            jnp.broadcast_to(self.scale, (model.config.num_layers,)), P(None)
        )
        return eqx.tree_at(
            lambda p: p.stacked_blocks.stacked.attn.qk_mult,
            model,
            values,
            is_leaf=lambda x: x is None,
        )


def grug_step(optimizer, mp, microbatches, tree, runtime_scale, audit=False):
    def step(policy):
        return train._make_train_step(
            optimizer,
            policy,
            z_loss_weight=1e-4,
            grad_accum_microbatches=microbatches,
            watch_config=train.WatchConfig(
                watch_targets=["grads"], split_scan_layers=False
            )
            if audit
            else None,
        )

    def scaled_step(state, inputs):
        batch, scale = inputs
        return step(ScaledCompute(mp, scale))(state, batch)

    return train._flat_train_step(scaled_step if runtime_scale else step(mp), tree)


def compile_grug(
    optimizer,
    mp,
    microbatches,
    tree,
    arrays,
    first,
    runtime_scale,
    audit=False,
    *,
    strict=False,
):
    start = perf_counter()
    native = grug_step(optimizer, mp, microbatches, tree, runtime_scale, audit)
    ref = native.lower(arrays, first)
    lowered = perf_counter()
    compiled = ref.compile(
        compiler_options={"xla_allow_excess_precision": False} if strict else None
    )
    end = perf_counter()
    report(
        impl="jax",
        lower=lowered - start,
        compile=end - lowered,
        memory=footprint(compiled.memory_analysis()),
    )

    return compiled, end - start


@dataclasses.dataclass(frozen=True)
class Pair:
    native: jax.stages.Compiled
    blood: Executable
    initialize: Callable


def dense_recipe(options, mesh):
    """Build the matched Grug and Blood specifications for one dense candidate."""
    base = vanilla()
    if options.optimizer == "muonh":
        optimizer_config, settings = hyperball.recipe(
            STEPS,
            BATCH,
            base.max_seq_len,
            base.hidden_dim,
            options.muonh_schedule,
            options.muonh_decay_power,
        )
        peak = optimizer_config.learning_rate
    else:
        peak = launch.adamw_learning_rate(
            train._compute_match_flops(model_config=base) * BATCH * STEPS
        )
        optimizer_config = AdamConfig(learning_rate=peak)
        settings = dict(lr=peak)
    m = dataclasses.replace(
        base, gpu_attention=options.attention, qk_mult=options.qk_mult
    )
    if options.tiny:
        m = dataclasses.replace(
            m,
            hidden_dim=16,
            head_dim=4,
            intermediate_dim=48,
            num_layers=2,
            vocab_size=32,
            initializer_std=0.125,
        )
    m = dataclasses.replace(
        m, max_seq_len=options.length, num_layers=options.layers or m.num_layers
    )
    m = configure_variants(m, options)
    if (
        "k" in options.sconv_sites
        and (m.inferred_head_dim * m.num_kv_heads) % mesh.size
    ):
        raise ValueError("K convolution channels must divide evenly across devices")
    shape = dict(
        batch=options.batch,
        length=m.max_seq_len,
        vocab=m.vocab_size,
        width=m.hidden_dim,
        hidden=m.intermediate_dim,
        layers=m.num_layers,
        heads=m.num_heads,
        kv_heads=m.num_kv_heads,
        **variant_fields(m),
    )
    if options.microbatches < 1 or options.batch % (mesh.size * options.microbatches):
        raise ValueError("batch must be divisible by devices × microbatches")
    config = dict(
        model=shape,
        compute=options.compute,
        donate=True,
        head_backward=options.head_backward,
        microbatches=options.microbatches,
        optimizer=settings,
    )
    if options.audit:
        config["audit"] = True
    if options.link_embedding:
        config["linked_embedding"] = True
    if options.link_loss:
        config["linked_loss"] = True
        config["vocab_tile"] = options.vocab_tile
    if options.link_attention:
        config["linked_attention"] = True
    if options.scan_layers:
        config["scan_layers"] = True
    if options.remat_layers:
        config["remat_layers"] = True
    if options.runtime_scale:
        config["runtime_scale"] = True
    else:
        config["qk_mult"] = options.qk_mult
    if mesh.size > 1:
        config.update(
            axes=[dict(name=k, size=v) for k, v in mesh.shape.items()], fsdp=True
        )
    return m, config, optimizer_config


def benchmark(options, mesh, reuse: Pair | None = None):
    m, config, optimizer_config = dense_recipe(options, mesh)
    peak = optimizer_config.learning_rate
    shape = config["model"]
    runtime = Runtime(backend=jax.default_backend())
    experiment = dict(
        model=shape,
        jax=jax.__version__,
        devices=mesh.size,
        microbatches=options.microbatches,
        chip=jax.devices()[0].device_kind,
        data="cache"
        if options.train_cache
        else ("fresh" if options.fresh else "cycle"),
        compile_first=options.first,
        head_backward=options.head_backward,
        seed=options.seed,
        compute=options.compute,
        attention=m.gpu_attention if runtime.backend == "gpu" else "reference",
        peak=peak,
        optimizer=options.optimizer,
        qk_mult=options.qk_mult,
        runtime_scale=options.runtime_scale,
        reused=reuse is not None,
        scan_layers=options.scan_layers,
        remat_layers=options.remat_layers,
        link_attention=options.link_attention,
        link_loss=options.link_loss,
        link_embedding=options.link_embedding,
        diagnostic=options.audit or bool(options.replay),
        vocab_tile=options.vocab_tile if options.link_loss else None,
    )

    if options.optimizer == "muonh":
        experiment["optimizer_config"] = config["optimizer"]
        experiment["replicated_grug_stacks"] = mesh.size == 1
    if options.sliding_window:
        experiment["reference_window_bounds"] = options.reference_window_bounds
    report(**experiment)
    if options.compile_only:
        compile_erythro(config, runtime, mesh, options.attention)
        return
    if options.batch // options.microbatches == 1:
        raise ValueError(
            "The pinned Grug segment mask needs at least two examples per microbatch."
        )
    start = perf_counter()
    dtype = jnp.float32 if options.compute == "fp32" else jnp.bfloat16
    policy = windows.WindowPolicy if options.reference_window_bounds else jmp.Policy
    mp = policy(jnp.float32, dtype, dtype)
    optimizer = (
        hyperball.reference(optimizer_config, STEPS, mesh)
        if options.optimizer == "muonh"
        else optimizer_config.build(STEPS)
    )
    key = jax.random.split(jax.random.PRNGKey(options.seed), 2)[1]
    if reuse is None:
        initialize = jax.jit(
            lambda k: train.initial_state(m, optimizer=optimizer, mp=mp, key=k)
        )
    else:
        initialize = reuse.initialize
    state = initialize(key)
    arrays, tree = jax.tree.flatten(state)
    jax.block_until_ready(arrays)
    report(init=perf_counter() - start)
    flops = 3 * train.forward_flops_per_token(state.params) * options.length
    peak_device = (
        device_flops_for_jax_device(jax.devices()[0].device_kind, options.compute)
        if runtime.backend != "cpu"
        else None
    )
    peak_total = peak_device * mesh.size if peak_device else None
    report(training_flops_per_sequence=flops, theoretical_flops_per_second=peak_total)
    evaluator = evaluation(options, mesh, mp, m) if options.eval_cache else None
    weights = unpack(state, options.scan_layers)
    recipe = dict(
        config=config,
        tokenizer=options.tokenizer,
        cache=options.train_cache,
        seed=options.seed,
        fresh=options.fresh,
        attention=options.attention,
        jax=jax.__version__,
    )
    if options.runtime_scale:
        recipe["qk_mult"] = options.qk_mult
    if options.resume:
        arrays, weights = load_pair(options.resume, recipe, arrays, weights)
    offset = int(weights["step"])
    if (
        offset != int(tree.unflatten(arrays).step)
        or offset < 0
        or offset + options.steps > STEPS
    ):
        raise ValueError("checkpoint steps must agree and fit in the 720-step schedule")
    source = (
        cached_batches(options, m, mesh, offset)
        if options.train_cache
        else synthetic_batches(options, m, mesh, offset)
    )
    first = next(source)
    jax.block_until_ready(first)
    order = ("jax", "erythro") if options.first == "jax" else ("erythro", "jax")
    controls = {}
    if options.runtime_scale:
        scale = jax.device_put(
            np.asarray(options.qk_mult, np.float32), NamedSharding(mesh, P())
        )
        controls["qk_mult"] = scale
        jax.block_until_ready(scale)

    def native_inputs(batch):
        return (batch, scale) if options.runtime_scale else batch

    if reuse is None:
        compile_time = {}
        for name in order:
            if name == "jax":
                compiled, compile_time[name] = compile_grug(
                    optimizer,
                    mp,
                    options.microbatches,
                    tree,
                    arrays,
                    native_inputs(first),
                    options.runtime_scale,
                    options.audit,
                )
            else:
                blood, compile_time[name] = compile_erythro(
                    config, runtime, mesh, options.attention
                )
    else:
        compiled, blood = reuse.native, reuse.blood
        compile_time = dict.fromkeys(order, 0.0)
    probes = {}
    if options.replay:
        probes[options.head_backward, options.link_attention] = blood
    if options.replay == "precision":
        strict_native, _ = compile_grug(
            optimizer,
            mp,
            options.microbatches,
            tree,
            arrays,
            native_inputs(first),
            options.runtime_scale,
            options.audit,
            strict=True,
        )
        strict_blood, _ = compile_erythro(
            config, runtime, mesh, options.attention, strict=True
        )
    if options.replay == "heads":
        other = "compute" if options.head_backward == "fp32" else "fp32"
        probes[other, options.link_attention], _ = compile_erythro(
            config | {"head_backward": other}, runtime, mesh, options.attention
        )
    if options.replay == "attention":
        other_link = not options.link_attention
        probes[options.head_backward, other_link], _ = compile_erythro(
            config | {"linked_attention": other_link}, runtime, mesh, options.attention
        )
    ports = {p.name: i for i, p in enumerate(blood.inputs)}
    slots = [
        (ports[p.name], i) for i, p in enumerate(blood.outputs) if p.name in weights
    ]
    out = {p.name: i for i, p in enumerate(blood.outputs)}
    args = blood.place(
        {k: v.copy() for k, v in weights.items()}
        | batch_inputs(first, options.microbatches)
        | controls
    )
    jax.block_until_ready(args)
    del weights, state
    durations = {"jax": [], "erythro": []}
    samples = {}
    triggered = set()
    for i in range(options.steps):
        batch = next(source) if i else first
        native_batch = native_inputs(batch)
        buffers = place_batch(batch, options.microbatches, ports, blood)
        jax.block_until_ready((buffers, batch))
        sample = i in (0, 1, 7, 36, options.steps - 1) or (offset + i + 1) % 100 == 0
        capture = options.replay in ("both", "precision") and (sample or options.audit)
        if capture:
            duplicate = [x.copy() for x in arrays]
            previous = {blood.inputs[t].name: args[t].copy() for t, _ in slots}
        if sample and probes and not capture:
            before = {
                k: v.copy()
                for k, v in unpack(tree.unflatten(arrays), options.scan_layers).items()
            }
            if options.replay == "attention":
                duplicate = jax.block_until_ready([x.copy() for x in arrays])
        for name in order if i % 2 == 0 else reversed(order):
            start = perf_counter()
            if name == "jax":
                arrays, metrics, watch = compiled(arrays, native_batch)
                jax.block_until_ready((arrays, metrics))
            else:
                for slot, buf in buffers:
                    args[slot] = buf
                results = blood.execute(args)
                for slot, src in slots:
                    args[slot] = results[src]
                jax.block_until_ready(results)
            durations[name].append(perf_counter() - start)
        if options.audit:
            stats = audit_step(tree.unflatten(arrays), watch, results, out)
            report(audit_index=offset + i, **stats)
            for impl, row in stats.items():
                if impl not in triggered and row["grad"] >= options.trigger:
                    triggered.add(impl)
                    if capture:
                        sample = True
        if sample:
            if capture:
                template = tree.unflatten(duplicate)
                before = unpack(template, options.scan_layers)
                blood_before = jax.device_get(previous)
                reverse = restore_adam(
                    template, blood_before, options.scan_layers, as_grug_model
                )
                repeated, reverse_metrics, _ = compiled(reverse, native_batch)
                blood_after = jax.device_get(
                    {blood.inputs[t].name: results[s] for t, s in slots}
                )
                report(
                    replay_index=offset + i,
                    replay_impl="jax",
                    incoming="erythro",
                    replay_loss=float(reverse_metrics["train/loss"]),
                    target_loss=float(results[out["loss"]]),
                    **compare(
                        blood_after,
                        unpack(tree.unflatten(repeated), options.scan_layers),
                        blood_before,
                    ),
                )
            ref_state = tree.unflatten(arrays)
            loss_jax = float(metrics["train/loss"])
            loss_er = float(results[out["loss"]])
            lr = float(results[out["lr"]])
            np.testing.assert_allclose(
                lr,
                ref_state.opt_state.hyperparams["learning_rate"],
                rtol=1e-5,
                atol=1e-10,
            )
            if options.optimizer == "muonh":
                np.testing.assert_allclose(
                    results[out["adam_lr"]],
                    ref_state.opt_state.hyperparams["adam_lr"],
                    rtol=1e-5,
                    atol=1e-10,
                )
            if not np.isfinite([loss_jax, loss_er]).all():
                raise ArithmeticError((loss_jax, loss_er))
            samples[offset + i] = {
                "jax/loss": loss_jax,
                "erythro/loss": loss_er,
                "lr": lr,
            }
            reference = unpack(ref_state, options.scan_layers)
            if options.replay in ("attention", "both", "precision"):
                if options.replay == "precision":
                    # Change arithmetic policy without changing parameters, moments or batch.
                    strict_leaves, strict_metrics, _ = strict_native(
                        [x.copy() for x in duplicate], native_batch
                    )
                    strict_state = unpack(
                        tree.unflatten(strict_leaves), options.scan_layers
                    )
                    strict_result = strict_blood(
                        {k: v.copy() for k, v in before.items()}
                        | batch_inputs(batch, options.microbatches)
                        | controls
                    )
                    strict_weights = jax.device_get(
                        {k: strict_result[k] for k in reference}
                    )
                    report(
                        precision_index=offset + i,
                        grug_delta=compare(reference, strict_state, before),
                        strict_pair=compare(strict_state, strict_weights, before),
                        strict_jax_loss=float(strict_metrics["train/loss"]),
                        strict_erythro_loss=float(strict_result["loss"]),
                    )
                repeated, second_metrics, _ = compiled(duplicate, native_batch)
                repeated_state = unpack(tree.unflatten(repeated), options.scan_layers)
                report(
                    replay_index=offset + i,
                    replay_impl="jax",
                    incoming="jax",
                    replay_loss=float(second_metrics["train/loss"]),
                    target_loss=loss_jax,
                    **compare(reference, repeated_state, before),
                )
            for (head, linked), probe in probes.items():
                replay = probe(
                    {k: v.copy() for k, v in before.items()}
                    | batch_inputs(batch, options.microbatches)
                    | controls
                )
                one = compare(
                    reference, jax.device_get({k: replay[k] for k in reference}), before
                )
                report(
                    replay_index=offset + i,
                    replay_impl="erythro",
                    incoming="jax",
                    replay_head=head,
                    replay_linked=linked,
                    replay_loss=float(replay["loss"]),
                    target_loss=loss_jax,
                    **one,
                )
            diff = compare(
                reference,
                jax.device_get({blood.inputs[t].name: results[s] for t, s in slots}),
            )
            report(
                index=offset + i,
                lr=lr,
                jax=loss_jax,
                erythro=loss_er,
                grad_norm=float(results[out["grad_norm"]]),
                **diff,
            )
    source.close()
    final = {blood.inputs[t].name: results[s] for t, s in slots}
    if options.save:
        save_pair(options.save, recipe, arrays, final)
    if evaluator is not None:
        reference = tree.unflatten(arrays).params
        recovered = as_grug_model(reference, final, options.scan_layers)
        for name, model in (("jax", reference), ("erythro", recovered)):
            if options.runtime_scale:
                model = ScaledCompute(mp, scale).with_scale(model)
            scores = train.eval_model(evaluator, model, prefix="eval")
            if options.require_paloma:
                for key in ("eval/paloma/macro_loss", "eval/paloma/macro_bpb"):
                    if not np.isfinite(float(scores[key])):
                        raise ArithmeticError(key)
            report(
                impl=name,
                validation={
                    k: float(v)
                    for k, v in scores.items()
                    if k.endswith(("loss", "bpb"))
                },
            )
    for name, series in durations.items():
        tail = np.array(series[options.warmup :]) * 1000
        median = float(np.median(tail))
        throughput = compute_instant_throughput(
            options.batch, median / 1000, options.length, flops, peak_total
        )
        report(
            impl=name,
            first_ms=series[0] * 1000,
            step_time_total=sum(series),
            tokens_per_second_at_median=throughput.tokens_per_second,
            mfu_percent_at_median=throughput.mfu,
            through_two=compile_time[name] + sum(series[:2]),
            n=len(tail),
            median_ms=median,
            p10_ms=float(np.percentile(tail, 10)),
            p90_ms=float(np.percentile(tail, 90)),
        )

    if options.profile:
        profile_pair(
            options.profile, compiled, arrays, native_batch, blood, args, slots
        )
    if options.wandb_offline:
        offline_metrics(
            options.wandb_offline,
            experiment,
            offset,
            durations,
            samples,
            flops,
            peak_total,
        )
    if options.runtime_scale:
        return Pair(compiled, blood, initialize)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fresh",
        action="store_true",
        help="generate a new synthetic batch at each step",
    )
    source.add_argument(
        "--train-cache", help="flat token cache available to this process"
    )
    parser.add_argument("--tokenizer", default=launch.V16384_TOKENIZER)
    parser.add_argument(
        "--require-paloma",
        action="store_true",
        help="require every Paloma validation tag and a distinct root per tag",
    )
    parser.add_argument(
        "--save", type=Path, help="new file for both flat training states"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume both states, steps counts additional updates",
    )
    parser.add_argument(
        "--eval-cache",
        action="append",
        default=[],
        metavar="NAME=ROOT",
        help="prebuilt validation cache root, repeat for each tagged split",
    )
    parser.add_argument(
        "--replay",
        nargs="?",
        const="current",
        choices=("current", "heads", "attention", "both", "precision"),
        help="replay sampled updates. precision adds a strict pair from the same Grug state to the two-way control",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="record gradient and moment norms every step, outside performance tests",
    )
    parser.add_argument(
        "--trigger",
        type=float,
        default=1.0,
        help="replay the first crossing per backend with --audit --replay both or precision",
    )
    parser.add_argument("--head-backward", choices=["fp32", "compute"], default="fp32")
    parser.add_argument(
        "--profile",
        type=Path,
        help="capture two additional steps per backend in a new directory after timing",
    )
    parser.add_argument(
        "--wandb-offline",
        type=Path,
        metavar="DIR",
        help="save step timings, analytic MFU and sampled losses locally after benchmarking",
    )
    layer_mode = parser.add_mutually_exclusive_group()
    layer_mode.add_argument(
        "--remat-layers",
        action="store_true",
        help="recompute unrolled Erythro layers in backward, incompatible with --scan-layers",
    )
    layer_mode.add_argument(
        "--scan-layers",
        action="store_true",
        help="stack Erythro weights and loop through the layers in both directions",
    )
    parser.add_argument(
        "--link-attention",
        action="store_true",
        help="link Grug's selected attention and pullback into Erythro",
    )
    parser.add_argument(
        "--link-loss",
        action="store_true",
        help="link Grug's fused loss and its gradient",
    )
    parser.add_argument(
        "--layers",
        type=int,
        help="vary depth on both implementations with the base schedule",
    )
    parser.add_argument(
        "--vocab-tile",
        type=int,
        default=8192,
        help="columns per tile for the linked loss only",
    )
    parser.add_argument(
        "--kv-heads", type=int, help="number of shared key and value heads"
    )
    parser.add_argument("--hidden", type=int, help="SwiGLU intermediate width")
    parser.add_argument(
        "--sconv-sites", choices=("k", "attn", "mlp"), nargs="+", default=[]
    )
    parser.add_argument(
        "--sconv-kernel",
        type=int,
        help="causal taps per site, including the current token",
    )
    parser.add_argument("--attn-xsa", action="store_true")
    parser.add_argument("--attn-output-gate", action="store_true")
    parser.add_argument(
        "--qk-norm", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--mla-latent",
        type=int,
        help="compress keys and values through a shared latent of this width",
    )
    parser.add_argument(
        "--mla-key-offset",
        action="store_true",
        help="take half the key channels from the previous token within a segment",
    )
    parser.add_argument(
        "--mla-norm",
        choices=("query", "key"),
        help="normalize only one side of MLA attention",
    )
    windows.add_arguments(parser)
    parser.add_argument("--embed-gated-norm", action="store_true")
    parser.add_argument("--sublayer-gated-norm", action="store_true")
    parser.add_argument("--final-gated-norm", action="store_true")
    parser.add_argument(
        "--attn-res-blocks",
        type=int,
        help="mix residuals across N blocks (requires unrolled layers without --remat-layers)",
    )
    parser.add_argument(
        "--link-embedding",
        action="store_true",
        help="reduce embedding scatter gradients in Grug order",
    )
    parser.add_argument("--optimizer", choices=("adamw", "muonh"), default="adamw")
    parser.add_argument("--muonh-schedule", choices=("linear", "cosine"))
    parser.add_argument("--muonh-decay-power", type=float)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--microbatches", type=int, default=1)
    parser.add_argument("--length", type=int, default=8)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=37)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--first", choices=["jax", "erythro"], default="erythro")
    parser.add_argument(
        "--edit",
        type=float,
        action="append",
        default=[],
        help="repeat in process with a different query multiplier, repeat for more edits",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--compute", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument(
        "--runtime-scale",
        action="store_true",
        help="compile once per backend and pass query scales as data",
    )
    parser.add_argument("--qk-mult", type=float, default=1.0)
    parser.add_argument(
        "--attention", choices=["reference", "gpu_fa4_cute"], default="reference"
    )
    options = parser.parse_args(argv)
    windows.validate(parser, options)
    if options.require_paloma and (not options.eval_cache or options.compile_only):
        parser.error("--require-paloma needs a scored run with --eval-cache entries")
    if options.optimizer == "muonh":
        if options.audit or options.replay not in (None, "current"):
            parser.error(
                "--optimizer muonh supports --replay current only and excludes --audit"
            )
        options.muonh_schedule = options.muonh_schedule or "linear"
        if options.muonh_decay_power is not None and not (
            np.isfinite(options.muonh_decay_power) and options.muonh_decay_power > 0
        ):
            parser.error("--muonh-decay-power must be finite and positive")
    elif options.muonh_schedule is not None or options.muonh_decay_power is not None:
        parser.error("MuonH schedules require --optimizer muonh")
    for size in (options.kv_heads, options.hidden):
        if size is not None and size < 1:
            parser.error("KV heads and intermediate width must be positive")
    if options.mla_latent is not None:
        if options.mla_latent < 1 or options.kv_heads is not None:
            parser.error(
                "--mla-latent requires a positive width and replaces --kv-heads"
            )
        if options.mla_norm and not options.qk_norm:
            parser.error("choose --mla-norm or --no-qk-norm")
    elif options.mla_norm or options.mla_key_offset:
        parser.error("--mla-norm and --mla-key-offset require --mla-latent")
    if options.attn_res_blocks is not None and (
        options.attn_res_blocks < 1
        or options.sliding_window
        or options.scan_layers
        or options.remat_layers
    ):
        parser.error(
            "--attn-res-blocks needs a positive block count and excludes --sliding-window, --scan-layers and --remat-layers"
        )
    if options.sconv_kernel is not None and (
        options.sconv_kernel < 1 or not options.sconv_sites
    ):
        parser.error("--sconv-kernel needs a positive tap count and --sconv-sites")
    if (options.save or options.resume or options.profile) and (
        options.edit or options.compile_only
    ):
        parser.error("use a single training configuration for profiles and checkpoints")
    if (
        (options.train_cache or options.eval_cache)
        and options.tiny
        and options.tokenizer == launch.V16384_TOKENIZER
    ):
        parser.error("provide a matching --tokenizer for a tiny cache test")
    if (
        not 0 <= options.warmup < options.steps <= STEPS
        or options.steps < 2
        or options.length < 4
        or options.batch <= 0
    ):
        parser.error("need 0 <= warmup < steps <= 720, length >= 4, batch >= 1")
    changes = [options.qk_mult, *options.edit]
    if not np.isfinite(changes).all() or len(set(changes)) != len(changes):
        parser.error("query multipliers must be finite and distinct")
    if options.vocab_tile < 1 or (options.vocab_tile != 8192 and not options.link_loss):
        parser.error("--vocab-tile requires a positive tile with --link-loss")
    if not np.isfinite(options.trigger) or options.trigger <= 0:
        parser.error("trigger must be finite and positive")
    if options.layers is not None and options.layers < 1:
        parser.error("layers must be positive")
    if options.link_loss and (
        options.head_backward != "fp32" or options.replay == "heads"
    ):
        parser.error("Grug's linked objective controls its own backward precision")
    if options.runtime_scale and options.compile_only:
        parser.error("runtime scales require a training run")
    if options.replay == "heads" and options.compute != "bf16":
        parser.error("both head precisions require BF16 compute")
    if (
        (options.link_attention or options.replay == "attention")
        and options.attention == "gpu_fa4_cute"
        and (
            options.compute != "bf16" or options.tiny or jax.default_backend() != "gpu"
        )
    ):
        parser.error("linked FA4 requires BF16, a GPU and the full head dimension")
    if jax.process_count() != 1:
        parser.error("the paired benchmark needs a single process")
    return options


def main():
    options = parse_args()
    changes = [options.qk_mult, *options.edit]
    with jax.set_mesh(mesh := compact_grug_mesh(replica_axis_size=1)):
        pair = None
        for value in changes:
            pair = benchmark(
                argparse.Namespace(**(vars(options) | {"qk_mult": value})), mesh, pair
            )


if __name__ == "__main__":
    main()
