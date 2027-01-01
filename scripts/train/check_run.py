"""Exercise Hemax's executable, checkpoint contract and NumPy interoperability."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib

import numpy as np

from bench_linker import slots

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "examples/recipes"
HEMAX = ROOT / "hemax"


def invoke(work, *args, reject=False):
    result = subprocess.run(args, cwd=work, text=True, capture_output=True)
    if reject:
        if result.returncode <= 0 or "StorageError" not in result.stderr:
            raise AssertionError(f"expected checkpoint rejection: {result.stderr}")
        return
    if result.returncode:
        raise RuntimeError(f"{args[:2]} failed: {result.stderr}")
    return json.loads(result.stdout)


def check_routes(directory, steps, k):
    files = sorted(directory.glob("*.npz"))
    names = [f"step-{i:08d}.npz" for i in range(1, steps + 1)]
    np.testing.assert_equal([f.name for f in files], names)
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_equal(sorted(data.files), ["expert_ids", "gate_weights"])
            ids, weights = data["expert_ids"], data["gate_weights"]
        for array, dtype in [(ids, np.int32), (weights, np.float32)]:
            np.testing.assert_equal(array.dtype, np.dtype(dtype))
            np.testing.assert_equal(array.shape, (2, 2, 8, k))
        if np.any((ids < 0) | (ids >= 4)) or np.any(np.diff(ids) == 0):
            raise AssertionError(f"invalid/repeated expert IDs in {path.name}")
        if not np.all((weights >= 0) & (weights <= 1)):
            raise AssertionError(f"invalid gate weights in {path.name}")
        if k > 1:
            np.testing.assert_allclose(weights.sum(-1), 1, atol=2e-6, rtol=0)
        elif not np.any((weights > 0) & (weights < 1)):
            raise AssertionError("top-one sigmoid weights were lost")
    return [path.read_bytes() for path in files]


def losses(run):
    return [run["initial_loss"], *(s["train_loss"] for s in run["steps"]), run["loss"]]


def check_stages(work, train, directory):
    """Check three actual weight updates, including unequal assistant counts."""
    base = dict(compute="fp32", z_loss=0, model=dict(batch=4, length=4))
    train(dict(training=base, trial=dict(steps=3), checkpoint="pre"))
    model = dict(batch=2, length=8, variants=dict(rope_theta=40000))
    cfg = base | dict(model=model, optimizer=dict(warmup=1))
    stage = dict(training=cfg, warm_start="pre", trial=dict(steps=3), checkpoint="lce")
    train(stage | dict(stop_after=1))
    parent, first = slots(work / "pre"), slots(work / "lce")
    # The first update has a zero learning rate. Transferred parameters
    # must be bit-identical even though the new optimizer clock advanced.
    for name, value in parent.items():
        if name.startswith(("model.", "lm_head.")):
            np.testing.assert_array_equal(first[name], value)
    assert first["step"] == 1
    train(stage | dict(resume="lce"))
    train(stage | dict(checkpoint="uninterrupted"))
    assert (work / "lce").read_bytes() == (work / "uninterrupted").read_bytes()

    def write(name, rows):
        (work / name).write_text("".join(json.dumps(row) + "\n" for row in rows))

    one = dict(input_ids=[5, 6, 7, 8], loss_mask=[0, 0, 1, 0])
    three = dict(input_ids=[1, 3, 5, 8, 2, 6], labels=[-100, -100, 5, 8, 2, -100])
    write("train", [one, three, three, one])
    write(
        "val",
        [
            one | dict(input_ids=[1, 6, 7, 8]),
            three | dict(input_ids=[4, 3, 5, 8, 2, 6]),
        ],
    )
    np.save(work / "base.npy", np.arange(16, dtype="<u4"))
    trial = dict(sft_files=["train", "val"], steps=2, replay_file="base.npy")
    sft = dict(training=cfg, warm_start="lce", trial=trial, checkpoint="sft")
    full = train(sft)["runs"][0]
    assert full["supervised_validation_targets"] == 4
    assert full["steps"][0]["supervised_targets"] == 4
    assert np.isfinite(full["steps"][-1]["replay_loss"])

    tensors = invoke(
        work, HEMAX, "sample", directory, json.dumps(sft | dict(checkpoint="probe"))
    )
    values = {
        x["name"]: np.asarray(x["bits"], "<u4").view("<f4").reshape(x["shape"])
        for x in tensors
    }
    logits = values["logits"].astype(np.float64)
    scored = logits[[0, 1, 1, 1], [1, 1, 2, 3]]
    expected = np.logaddexp.reduce(scored, axis=1) - scored[np.arange(4), [7, 5, 8, 2]]
    np.testing.assert_allclose(
        full["steps"][0]["train_loss"], expected.mean(), atol=2e-6, rtol=0
    )

    train(sft | dict(stop_after=1, checkpoint="part"))
    part = slots(work / "part")
    scale = full["steps"][0]["clip_scale"]
    for name, value in part.items():
        if name.startswith("mu/"):
            grad = values["grad/" + name[3:]]
            np.testing.assert_allclose(value, 0.1 * scale * grad, atol=2e-6, rtol=2e-5)
    train(sft | dict(resume="part", checkpoint="restored"))
    assert (work / "sft").read_bytes() == (work / "restored").read_bytes()
    mesh = cfg | dict(axes=[dict(name="data", size=2)])
    train(sft | dict(training=mesh, checkpoint="dp", prefetch=True))
    distributed = slots(work / "dp")
    reference = slots(work / "sft")
    for name, value in reference.items():
        np.testing.assert_allclose(
            distributed[name], value, atol=2e-6, rtol=2e-5, err_msg=name
        )

    # A different masked suffix must not affect earlier predictions or gradients.
    write("train", [one | dict(input_ids=[5, 6, 7, 9]), three, three, one])
    train(sft | dict(checkpoint="suffix"))
    for name, value in slots(work / "suffix").items():
        np.testing.assert_array_equal(value, reference[name])
    write("train", [one, three, three, one])
    train(sft | dict(warm_start="pre", resume="part"), reject=True)
    # Halving both head counts keeps the QKV weight shapes unchanged.
    different = cfg | dict(model=model | dict(heads=2, kv_heads=1))
    train(sft | dict(training=different, checkpoint="wrong-heads"), reject=True)
    write("train", [one | dict(loss_mask=[0, 1, 1, 0]), three, three, one])
    train(sft | dict(resume="part"), reject=True)


def check_policy(work, train, directory):
    """Compare actual sampled actions and the clipped head gradient with NumPy."""
    model = dict(batch=4, vocab=4, length=5)
    cfg = dict(compute="fp32", z_loss=0, model=model, optimizer=dict(warmup=0, clip=50))
    tasks = dict(
        train=[dict(prompt=[0, 2], answer=[1])],
        validation=[dict(prompt=[i, 3], answer=[1]) for i in range(4)],
    )
    path = work / "tasks"
    path.write_text(json.dumps(tasks))
    rl = dict(tasks=path.name, group_size=4, max_tokens=2, eos=1)
    recipe = dict(
        training=cfg,
        trial=dict(steps=2),
        checkpoint="online",
        rl=rl | dict(capture=True, max_attempts=10),
    )
    online = train(recipe)["runs"][0]["steps"]
    assert online[0]["rl"]["sampled_actions"] >= online[0]["rl"]["actions"]
    train(recipe | dict(stop_after=1, checkpoint="part"))
    train(recipe | dict(resume="part", checkpoint="restored"))
    assert (work / "online").read_bytes() == (work / "restored").read_bytes()
    path.write_text(json.dumps(tasks, indent=2))
    train(recipe | dict(resume="part"), reject=True)

    groups = online[0]["rl"]["groups"]
    samples = groups[0]["samples"]
    prompt = groups[0]["prompt"]
    rows = []
    for s in samples:
        assert s["reward"] == (s["tokens"] == [1])
        rows.append(
            dict(
                input_ids=prompt + s["tokens"],
                loss_mask=[0] * len(prompt) + [1] * len(s["tokens"]),
            )
        )
    # Get hidden states from a separate cross-entropy graph at the same seed.
    (work / "train").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (work / "val").write_text(
        (json.dumps(dict(input_ids=[2, 1], loss_mask=[0, 1])) + "\n") * 4
    )
    probe = dict(
        training=cfg,
        trial=dict(sft_files=["train", "val"], steps=1),
        checkpoint="probe",
    )
    tensors = invoke(work, HEMAX, "sample", directory, json.dumps(probe))
    values = {
        x["name"]: np.asarray(x["bits"], "<u4")
        .view("<f4")
        .reshape(x["shape"])
        .astype(float)
        for x in tensors
    }
    actions = [
        (i, len(prompt) + j - 1, t)
        for i, s in enumerate(samples)
        for j, t in enumerate(s["tokens"])
    ]
    row, pos, token = np.array(actions).T
    logits = values["logits"][row, pos]
    prob = np.exp(logits - np.logaddexp.reduce(logits, axis=1, keepdims=True))
    lp = np.log(prob[np.arange(len(row)), token])
    np.testing.assert_allclose(
        lp, np.concatenate([s["logprobs"] for s in samples]), atol=2e-6, rtol=0
    )
    reward = np.array([s["reward"] for s in samples])
    adv = ((reward - reward.mean()) / reward.std())[row]
    # Force one clip on each side and leave other actions differentiable.
    ratio = np.ones_like(lp)
    ratio[np.flatnonzero(adv > 0)[0]] = 1.5
    ratio[np.flatnonzero((adv < 0) & (lp < np.log(0.6)))[0]] = 0.6
    for i, s in enumerate(samples):
        s["logprobs"] = (lp - np.log(ratio))[row == i].tolist()
    path.write_text(
        json.dumps(dict(validation=tasks["validation"], batches=[groups, groups]))
    )
    replay = recipe | dict(rl=rl | dict(max_lag=1), checkpoint="replay", stop_after=1)
    step = train(replay)["runs"][0]["steps"][0]
    gain = np.minimum(ratio * adv, ratio.clip(0.8, 1.28) * adv)
    np.testing.assert_allclose(step["train_loss"], -gain.mean(), atol=2e-6, rtol=0)
    np.testing.assert_allclose(step["clip_fraction"], 2 / len(row), atol=1e-7, rtol=0)
    hidden = values["model.layers.1.hidden"][row, pos]
    hidden /= np.sqrt(np.mean(hidden**2, axis=1, keepdims=True) + 1e-5)
    prob[np.arange(len(row)), token] -= 1
    gradient = ((adv * (ratio == 1))[:, None] * prob).T @ hidden / len(row)
    expected = 0.1 * gradient
    np.testing.assert_allclose(
        slots(work / "replay")["mu/lm_head.weight"], expected, atol=2e-6, rtol=2e-5
    )
    # A group spans both devices. Its second use is one policy version late.
    mesh = cfg | dict(axes=[dict(name="data", size=2)])
    train(replay | dict(training=mesh, checkpoint="dp"))
    reference = slots(work / "replay")
    for name, value in slots(work / "dp").items():
        np.testing.assert_allclose(
            value, reference[name], atol=2e-6, rtol=2e-5, err_msg=name
        )
    tail = train(replay | dict(resume="replay", stop_after=0))
    assert tail["runs"][0]["steps"][0]["rl"]["max_lag"] == 1


def check_resume(work, train):
    source, held = work / "train", work / "held"
    source.write_bytes(bytes(range(80)))
    held.write_bytes(bytes(range(160, 176)))
    trial = dict(steps=5, seeds=[17], files=[source.name, held.name])
    variants = dict(moe_experts=4, moe_top_k=2, moe_dense_layers=1)
    model = dict(layers=3, batch=2, length=8, vocab=256, variants=variants)
    cfg = dict(compute="fp32", donate=True, audit=True, model=model)
    traced = cfg | dict(trace_routes=True)
    recipe = dict(
        training=traced, trial=trial, validate_every=2, routes="full", checkpoint="end"
    )
    resolved = invoke(work, HEMAX, "resolve", json.dumps(recipe))
    plan = invoke(work, HEMAX, "plan", json.dumps(recipe))
    np.testing.assert_equal(invoke(work, HEMAX, "plan", json.dumps(resolved)), plan)
    np.testing.assert_equal(plan["route_bytes_per_update"], 2 * 2 * 8 * 2 * 8)
    np.testing.assert_equal(plan["train_tokens"], 80)
    np.testing.assert_equal(plan["scored_targets_per_batch"], 14)
    report = train(recipe)
    np.testing.assert_equal(report["plan"], plan)
    (full,) = report["runs"]
    split = recipe | dict(routes="split", checkpoint="start", stop_after=2)
    (first,) = train(split)["runs"]
    resume = recipe | dict(routes="split", checkpoint="resumed", resume="start")
    (rest,) = train(resume)["runs"]
    np.testing.assert_equal(rest["start"], 2)
    np.testing.assert_equal(first["loss"], rest["initial_loss"])
    np.testing.assert_equal(rest["loss"], full["loss"])
    combined = first["steps"] + rest["steps"]
    np.testing.assert_equal([s["step"] for s in combined], [1, 2, 3, 4, 5])
    limit = resolved["training"]["optimizer"]["clip"]
    for step in combined:
        expected = min(1.0, limit / step["gradient_norm"])
        np.testing.assert_allclose(step["clip_scale"], expected, rtol=2e-6)
    for key in (
        "train_loss",
        "learning_rate",
        "gradient_norm",
        "clip_scale",
        "validation",
    ):
        np.testing.assert_equal(
            [s[key] for s in combined], [s[key] for s in full["steps"]]
        )
    np.testing.assert_equal(
        [s["step"] for s in combined if s["validation"] is not None], [2, 4, 5]
    )
    if (work / "resumed").read_bytes() != (work / "end").read_bytes():
        raise AssertionError("restart changed final parameters or optimizer state")
    if check_routes(work / "full", 5, 2) != check_routes(work / "split", 5, 2):
        raise AssertionError("restart changed routing traces")
    (plain,) = train(dict(training=cfg, trial=trial))["runs"]
    np.testing.assert_allclose(losses(full), losses(plain), rtol=2e-5, atol=2e-6)
    np.testing.assert_equal(plain["expert_counts"], full["expert_counts"])
    for i in (1, 2):
        np.testing.assert_equal(
            sum(full["expert_counts"][f"model.layers.{i}.mlp.counts"]), 32
        )

    train(resume | dict(training=traced | dict(z_loss=0.02)), reject=True)
    # Mutate an unseen training row at the same path and length.
    source.write_bytes(bytes(range(79)) + b"\xff")
    train(resume, reject=True)
    source.write_bytes(bytes(range(80)))
    raw = bytearray((work / "start").read_bytes())
    (work / "bad").write_bytes(raw[:-1])
    train(resume | dict(resume="bad"), reject=True)
    raw[-5] ^= 1
    (work / "bad").write_bytes(raw)
    train(resume | dict(resume="bad"), reject=True)
    struct.pack_into("<f", raw, len(raw) - 8, float("nan"))
    struct.pack_into("<I", raw, len(raw) - 4, zlib.crc32(raw[:-4]))
    (work / "bad").write_bytes(raw)
    train(resume | dict(resume="bad"), reject=True)

    held.write_bytes(bytes(range(192, 208)))
    (changed,) = train(dict(training=cfg, trial=trial))["runs"]
    np.testing.assert_equal(losses(changed)[1:-1], losses(plain)[1:-1])
    if changed["loss"] == plain["loss"]:
        raise AssertionError("scoring ignored the changed held-out file")
    top_one = model | dict(variants=variants | dict(moe_top_k=1))
    train(
        dict(training=traced | dict(model=top_one), trial=dict(steps=1), routes="one")
    )
    check_routes(work / "one", 1, 1)
    return full["loss"]


def check_scan(work, train, directory, cuda):
    variants = dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8)
    cfg = dict(
        compute="bf16",
        donate=True,
        audit=True,
        scan_layers=True,
        microbatches=2,
        model=dict(hidden=8, variants=variants),
    )
    trial = dict(steps=3, seeds=[31, 17], data_seed=7)
    runs = train(dict(training=cfg, trial=trial))["runs"]
    np.testing.assert_equal([x["seed"] for x in runs], trial["seeds"])
    compare = not cuda and HEMAX.is_file()
    if compare:
        native = invoke(
            work,
            HEMAX,
            "probe",
            "native",
            directory,
            json.dumps(cfg),
            json.dumps(trial),
        )
        for run, ref in zip(runs, native["trials"], strict=True):
            np.testing.assert_equal(run["expert_counts"], ref["expert_counts"])
            np.testing.assert_equal(
                [
                    run["seed"],
                    run["initial_loss"],
                    run["loss"],
                    run["steps"][-1]["train_loss"],
                ],
                [ref[k] for k in ("seed", "initial_loss", "loss", "last_train_loss")],
            )
    return compare


def check_pairs(work, train, directory, cuda):
    experiment = json.loads((RECIPES / "compare.json").read_text())
    experiment["trial"].update(steps=5, seeds=[31, 17])
    experiment["candidate"]["optimizer"] = {"clip": 0.0}
    command = "compare-cuda" if cuda else "compare"
    report = invoke(work, HEMAX, command, directory, json.dumps(experiment))
    pairs = report["pairs"]
    np.testing.assert_equal([row["candidate_first"] for row in pairs], [False, True])
    for name in ("baseline", "candidate"):
        standalone = train(dict(training=experiment[name], trial=experiment["trial"]))
        np.testing.assert_equal(report[name], standalone["plan"])
        for row, result in zip(pairs, standalone["runs"], strict=True):
            np.testing.assert_equal(row["seed"], result["seed"])
            for field in ("initial_loss", "loss", "expert_counts"):
                np.testing.assert_equal(row[name][field], result[field])
            if name == "candidate":
                for item in result["steps"]:
                    np.testing.assert_equal(
                        [item["gradient_norm"], item["clip_scale"]], [None, None]
                    )
    deltas = [
        np.float32(p["candidate"]["loss"]) - np.float32(p["baseline"]["loss"])
        for p in pairs
    ]
    np.testing.assert_equal(
        report["candidate_wins"], np.count_nonzero(np.array(deltas) < 0)
    )
    np.testing.assert_equal(report["ties"], np.count_nonzero(np.array(deltas) == 0))
    np.testing.assert_allclose(
        report["mean_loss_delta"], np.mean(deltas, dtype=np.float64), rtol=1e-7
    )


def check_sharded(work, train):
    """Keep the global stream fixed while sharding routes and donated state updates."""
    training = dict(
        compute="fp32",
        precision="HIGHEST",
        donate=True,
        audit=True,
        trace_routes=True,
        balance=0.01,
        model=dict(batch=4, hidden=8, variants=dict(moe_experts=4, moe_top_k=2)),
    )
    trial = dict(steps=3, seeds=[31], data_seed=7)
    cfg = dict(training=training, trial=trial, validate_every=1, routes="single")
    mesh = training | dict(axes=[dict(name="data", size=2)])
    parallel = cfg | dict(training=mesh, routes="parallel", checkpoint="end-mesh")
    control = train(cfg)["runs"][0]
    report = train(parallel)
    np.testing.assert_equal(report["plan"]["partitions"], 2)
    run = report["runs"][0]
    np.testing.assert_allclose(losses(run), losses(control), rtol=2e-5, atol=2e-6)
    np.testing.assert_equal(run["expert_counts"], control["expert_counts"])
    for step in range(1, trial["steps"] + 1):
        name = f"step-{step:08d}.npz"
        with (
            np.load(work / "single" / name) as ref,
            np.load(work / "parallel" / name) as actual,
        ):
            np.testing.assert_array_equal(actual["expert_ids"], ref["expert_ids"])
            np.testing.assert_allclose(
                actual["gate_weights"], ref["gate_weights"], rtol=2e-5, atol=2e-6
            )
    # Restart on the original topology and check every byte of optimizer state.
    train(parallel | dict(routes="partial", checkpoint="begin-mesh", stop_after=1))
    train(
        parallel
        | dict(routes="partial", resume="begin-mesh", checkpoint="restored-mesh")
    )
    if (work / "end-mesh").read_bytes() != (work / "restored-mesh").read_bytes():
        raise AssertionError(
            "partitioned restart changed parameters or optimizer state"
        )
    train(cfg | dict(resume="begin-mesh"), reject=True)


def check_finite(work, directory):
    # Top-k consumes every expert, so the selection code has intentional -Inf masks.
    shape = dict(layers=1, width=8, heads=2, hidden=8)
    moe = shape | dict(variants=dict(moe_experts=2, moe_top_k=2))
    recipe = dict(
        training=dict(compute="fp32", donate=True, model=moe), trial=dict(steps=2)
    )
    args = [HEMAX, "train", directory]
    overflow_cases = [
        (dict(qk_mult=3.4e38), "nonfinite validation: forward"),
        (
            dict(compute="fp32", optimizer=dict(lr=3.2e38, warmup=0, decay=100.0)),
            "nonfinite step 1: optimizer",
        ),
    ]

    def check_overflow(idx, config, expected):
        case_dir = work / f"overflow-{idx}"
        case_dir.mkdir()
        bad = dict(
            training=config | dict(model=shape),
            check_finite=True,
            checkpoint="unstable",
        )
        result = subprocess.run(
            [*args, json.dumps(bad)], cwd=case_dir, text=True, capture_output=True
        )
        if (
            result.returncode <= 0
            or f"{expected} %v" not in result.stderr
            or "tensor<" not in result.stderr
        ):
            raise AssertionError(f"missing {expected} diagnostic: {result.stderr}")
        if (case_dir / "unstable").exists():
            raise AssertionError("saved a nonfinite step")

    # Finite inputs that overflow at different points, including an optimizer
    # update after a finite loss. A failed step must never replace a checkpoint.
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_unchecked = pool.submit(invoke, work, *args, json.dumps(recipe))
        f_checked = pool.submit(
            invoke, work, *args, json.dumps(recipe | dict(check_finite=True))
        )
        f_overflows = [
            pool.submit(check_overflow, idx, config, expected)
            for idx, (config, expected) in enumerate(overflow_cases)
        ]
        unchecked = f_unchecked.result()
        checked = f_checked.result()
        for future in f_overflows:
            future.result()
    np.testing.assert_allclose(
        losses(checked["runs"][0]), losses(unchecked["runs"][0]), rtol=2e-5, atol=2e-6
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    directory = args.pjrt_dir.resolve()
    command = "train-cuda" if args.cuda else "train"
    with ExitStack() as stack:
        work = Path(stack.enter_context(TemporaryDirectory()))
        if not os.environ.get("HEMAX_PJRT_CACHE_DIR"):
            os.environ["HEMAX_PJRT_CACHE_DIR"] = stack.enter_context(
                TemporaryDirectory()
            )

        def make_train(subdir):
            def train(recipe, reject=False):
                return invoke(
                    subdir, HEMAX, command, directory, json.dumps(recipe), reject=reject
                )

            return train

        if args.cuda:
            train = make_train(work)
            check_pairs(work, train, directory, True)
            final = check_resume(work, train)
            compared = check_scan(work, train, directory, True)
        else:
            tasks = {}
            with ThreadPoolExecutor(max_workers=min(5, os.cpu_count() or 1)) as pool:
                for name, fn in (
                    ("stages", lambda d: check_stages(d, make_train(d), directory)),
                    ("policy", lambda d: check_policy(d, make_train(d), directory)),
                    ("sharded", lambda d: check_sharded(d, make_train(d))),
                    ("finite", lambda d: check_finite(d, directory)),
                    (
                        "pairs",
                        lambda d: check_pairs(d, make_train(d), directory, False),
                    ),
                    ("resume", lambda d: check_resume(d, make_train(d))),
                    ("scan", lambda d: check_scan(d, make_train(d), directory, False)),
                ):
                    subdir = work / name
                    subdir.mkdir()
                    tasks[name] = pool.submit(fn, subdir)
                results = {name: future.result() for name, future in tasks.items()}
            final = results["resume"]
            compared = results["scan"]
    print(json.dumps(dict(command=command, restart_loss=final, native_parity=compared)))
