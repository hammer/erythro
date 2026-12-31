"""Check complete updates, then benchmark isolated native Blood processes."""

import argparse
import binascii
import json
import math
import os
import re
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "hemax"


def slots(path):
    """Read HEMAXCP1 data without confusing different graph identities with state changes."""
    data = path.read_bytes()
    if data[:8] != b"HEMAXCP1" or binascii.crc32(data[:-4]) != int.from_bytes(
        data[-4:], "little"
    ):
        raise ValueError("bad checkpoint")
    i = 8

    def number():
        nonlocal i
        (n,) = struct.unpack_from("<Q", data, i)
        i += 8
        return n

    def name():
        nonlocal i
        n = number()
        i += n
        return data[i - n : i].decode()

    name()
    step = number()
    state = {}
    for _ in range(number()):
        key = name()
        dims = tuple(number() for _ in range(number()))
        x = np.frombuffer(data, "<f4", math.prod(dims), i).reshape(dims)
        i += x.nbytes
        if not np.isfinite(x).all() or key in state:
            raise ValueError(key)
        state[key] = x
    if i != len(data) - 4 or state["step"].item() != step:
        raise ValueError("checkpoint length or time")
    return state


def binding(cfg, arm, work, args):
    if arm == "builtin":
        return cfg
    model = cfg["model"]
    n = model["batch"] // cfg.get("microbatches", 1)
    length = model["length"]
    width = model["width"]
    vocab = model["vocab"]
    bf = cfg["compute"] == "bf16"
    fmt = "bf16" if bf else "f32"
    check = json.loads(
        subprocess.check_output(
            [
                ROOT / "hemax",
                "emit",
                "kernels",
                json.dumps(cfg | dict(linked_embedding=True)),
            ]
        )
    )
    spec = dict(symbol="embedding_vjp")
    assert check == [
        spec
        | dict(
            inputs=[f"tensor<{n}x{length}xi32>", f"tensor<{n}x{length}x{width}x{fmt}>"],
            outputs=[f"tensor<{vocab}x{width}x{fmt}>"],
        )
    ]
    if arm == "stablehlo":
        src = "embedding_bf16.mlir" if bf else "embedding.mlir"
        text = (ROOT / "examples/kernels" / src).read_text()
        text = (
            text.replace("2x8x16x", f"{n}x{length}x{width}x")
            .replace("2x8xi32", f"{n}x{length}xi32")
            .replace("32x16x", f"{vocab}x{width}x")
        )
        f = work / src
        f.write_text(text)
        spec["stablehlo"] = str(f)
    else:
        spec["ffi"] = dict(
            library=str(args.ffi),
            platform="cuda" if args.cuda else "cpu",
            handler="hemax_embedding_bf16_vjp" if bf else "hemax_embedding_vjp",
        )
    return cfg | dict(linked_embedding=True, kernels=[spec])


def invoke(args, work, n, recipe, cache, arm, dump=None):
    env = dict(os.environ, HEMAX_PJRT_CACHE_DIR=str(cache))
    if dump:
        dump.mkdir(parents=True)
        env["XLA_FLAGS"] = (
            env.get("XLA_FLAGS", "") + f" --xla_dump_to={dump} --xla_dump_hlo_as_text"
        )
    if args.cuda:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(n)))
    cmd = [
        RUN,
        "train-cuda" if args.cuda else "train",
        args.pjrt_dir,
        json.dumps(recipe),
    ]
    if arm == "ffi":
        cmd.append("--allow-ffi")
    start = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=work, capture_output=True, env=env, text=True, timeout=900
    )
    wall = time.perf_counter() - start
    if proc.returncode:
        raise RuntimeError(f"{arm} failed: {proc.stderr[-3000:]}")
    result = json.loads(proc.stdout)
    if result["plan"]["partitions"] != n:
        raise ValueError("wrong device count")
    return result, proc.stderr.count("PJRT cache hit"), wall


def check(args, work, n):
    recipe = json.loads((ROOT / "examples/recipes/mesh.json").read_text())
    if n == 1:
        cmd = "compare-cuda" if args.cuda else "compare"
        paired = subprocess.check_output(
            [RUN, cmd, args.pjrt_dir, "examples/recipes/kernels.json"],
            cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
        )
        for pair in json.loads(paired)["pairs"]:
            np.testing.assert_allclose(
                pair["baseline"]["loss"],
                pair["candidate"]["loss"],
                rtol=2e-5,
                atol=2e-6,
            )
    cfg = recipe["training"]
    cfg["axes"] = [dict(name="data", size=n)] if n > 1 else []
    cfg["model"].update(vocab=32, length=8, width=16)
    if n > 1:
        compare_updates(args, work, n, recipe, "mesh")
    cfg["model"].update(vocab=256)
    # Every shard gets several copies of token 7. Distinct row suffixes make
    # omission or duplication of a rank visible in the optimizer moments.
    train = work / "train.bin"
    held = work / "held.bin"
    train.write_bytes(
        b"".join(bytes([7, 7, i + 1, 7, i + 2, 7, 7, 8]) for i in range(16))
    )
    held.write_bytes(bytes(range(128, 256)))
    recipe.update(
        trial=dict(steps=1, seeds=[31], data_seed=7, files=[str(train), str(held)])
    )
    cfg["optimizer"] = dict(warmup=0, clip=0, min_ratio=1)
    compare_updates(args, work, n, recipe, "repeated")
    if args.cuda and n == 1:
        cfg.update(compute="bf16")
        compare_updates(args, work, n, recipe, "repeated-bf16")


def compare_updates(args, work, n, recipe, case):
    recipe = recipe.copy()
    cfg = recipe["training"]
    for arm in ["builtin", "stablehlo"] + (["ffi"] if args.ffi else []):
        path = work / f"{case}-{arm}"
        recipe.update(training=binding(cfg, arm, work, args), checkpoint=str(path))
        r, _, _ = invoke(args, work, n, recipe, work / "check", arm)
        run = r["runs"][0]
        state = slots(path)
        scores = [
            run["initial_loss"],
            *[item["train_loss"] for item in run["steps"]],
            run["loss"],
        ]
        if arm == "builtin":
            ref, counts, losses = state, run["expert_counts"], scores
            assert counts
            if case.startswith("repeated"):
                assert np.linalg.norm(ref["mu/model.embed_tokens.weight"][7]) > 0
        assert ref.keys() == state.keys() and run["expert_counts"] == counts
        np.testing.assert_allclose(scores, losses, rtol=2e-5, atol=2e-6)
        for k, x in state.items():
            np.testing.assert_allclose(x, ref[k], rtol=2e-5, atol=2e-6, err_msg=k)
        emit(
            dict(
                test=case,
                devices=n,
                arm=arm,
                slots=len(state),
                loss=run["loss"],
                expert_counts=counts,
                max_abs=max(float(np.max(abs(x - ref[k]))) for k, x in state.items()),
            )
        )


def emit(row):
    print(json.dumps(row), flush=True)


def timings(args, work, n, kind):
    # Same model and activation population at every device count.
    variants = (
        dict(moe_experts=8, moe_top_k=2, moe_shared_hidden=64) if kind == "moe" else {}
    )
    model = dict(
        batch=16,
        length=32,
        width=64,
        hidden=96,
        layers=2,
        heads=4,
        kv_heads=2,
        vocab=256,
        variants=variants,
    )
    cfg = dict(
        model=model,
        microbatches=2,
        compute="bf16",
        donate=True,
        axes=[dict(name="data", size=n)] if n > 1 else [],
    )
    recipe = dict(
        trial=dict(steps=args.steps + args.warmup, seeds=[31], data_seed=7),
        profile_memory=args.cuda,
    )
    arms = ["builtin", "stablehlo"] + (
        ["ffi"] if args.ffi and n == 1 and args.cuda else []
    )
    if args.profile_dir:
        recipe["trial"]["steps"] = 3
        for arm in arms:
            recipe["training"] = binding(cfg, arm, work, args)
            dump = args.profile_dir / f"{kind}-{n}-{arm}"
            invoke(args, work, n, recipe, work / f"profile-{kind}-{arm}", arm, dump)
            # The update has all three optimizer banks. The score has weights only.
            modules = list(dump.glob("*after_optimizations.txt"))
            if not modules:
                raise ValueError(f"missing optimized HLO in {dump}")
            path = max(modules, key=lambda x: x.stat().st_size)
            hlo = path.read_text()
            opcodes = (
                "fusion",
                "copy",
                "custom-call",
                "all-gather",
                "all-reduce",
                "reduce-scatter",
            )
            counts = {
                op: len(re.findall(rf" {op}(?:-start)?\(", hlo)) for op in opcodes
            }
            emit(
                dict(test=kind, devices=n, arm=arm, static_hlo=counts, module=path.name)
            )
        return
    for repeat in range(args.repeats):
        for arm in arms if repeat % 2 == 0 else reversed(arms):
            recipe["training"] = binding(cfg, arm, work, args)
            cache = work / f"{kind}-{repeat}-{arm}"
            for start in ["cold", "restart"]:
                r, hits, wall = invoke(args, work, n, recipe, cache, arm)
                trial = r["runs"][0]
                delta = [i["update_ns"] / 1e6 for i in trial["steps"][args.warmup :]]
                if len(delta) != args.steps or not all(
                    math.isfinite(t) and t > 0 for t in delta
                ):
                    raise ValueError("invalid samples")
                if start == "cold":
                    initial = trial["loss"]
                np.testing.assert_allclose(initial, trial["loss"], rtol=2e-5, atol=2e-6)
                emit(
                    dict(
                        test=kind,
                        devices=n,
                        arm=arm,
                        repeat=repeat,
                        start=start,
                        cache_hits=hits,
                        link_ms=r["link_ns"] / 1e6,
                        prepare_ms=r["prepare_ns"] / 1e6,
                        trace_compile_ms=r["trace_compile_ns"] / 1e6,
                        first_ms=r["first_update_ns"] / 1e6,
                        median_ms=statistics.median(delta),
                        p95_ms=sorted(delta)[math.ceil(0.95 * len(delta)) - 1],
                        tokens_per_second=model["batch"]
                        * model["length"]
                        * 1000
                        / statistics.mean(delta),
                        peak_bytes=r["peak_bytes"],
                        loss=trial["loss"],
                        wall=wall,
                        steps=len(delta),
                    )
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pjrt-dir", type=Path, required=True)
    p.add_argument(
        "--ffi", type=Path, help="opt in to loading the trusted example library"
    )
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--devices", type=int, nargs="+", default=[1, 2, 8])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true")
    mode.add_argument(
        "--profile-dir",
        type=Path,
        help="Fresh directory for optimized HLO and memory reports",
    )

    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    args.pjrt_dir = args.pjrt_dir.resolve(strict=True)
    if args.ffi:
        args.ffi = args.ffi.resolve(strict=True)
    if args.profile_dir:
        args.profile_dir = args.profile_dir.resolve()
        args.profile_dir.mkdir()
    for n in args.devices:
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            if not args.profile_dir:
                check(args, work, n)
            if args.timing or args.profile_dir:
                for kind in ["dense", "moe"]:
                    timings(args, work, n, kind)
