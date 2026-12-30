"""Check real aliasing, precision and placement with one or more local devices."""

import json
import unittest

import jax
import numpy as np

from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from host import Runtime, bytecode, emit, jit, load_module


def sample(fn):
    rng = np.random.default_rng(47)
    feed = {}
    for p in fn.inputs:
        if p.name == "tokens":
            data = rng.integers(0, 32, size=p.shape, dtype=np.int32)
        elif p.name == "segments":
            data = np.zeros(p.shape, np.int32)
        elif p.name == "weights":
            data = np.ones(p.shape, np.float32)
        elif p.name.startswith(("mu/", "nu/")) or p.name == "step":
            data = np.zeros(p.shape, np.float32)
        else:
            data = rng.normal(0, 0.2, size=p.shape).astype(np.float32)
        feed[p.name] = data
    return feed


class RuntimeTests(unittest.TestCase):
    def test_bytecode_loop_executes_the_same_update(self):
        spec = json.loads(emit("train", '{"scan_layers":true}'))
        with mlir.make_ir_context():
            binary = bytecode(ir.Module.parse(spec["mlir"]))
        text = load_module(spec, Runtime())
        packed = load_module(spec | {"mlir": binary}, Runtime())
        feed = sample(text)
        feed["step"] = np.asarray(7, np.float32)
        expected = text(feed)
        result = packed(feed)
        for name, value in expected.items():
            np.testing.assert_array_equal(result[name], value, err_msg=name)

    def test_aliases_follow_names_across_reordered_outputs(self):
        runtime = Runtime(device_ids=(jax.local_devices()[-1].id,))
        baseline = jit("train", "{}", strict=True, runtime=runtime)
        donated = jit("train", '{"donate":true}', strict=True, runtime=runtime)
        self.assertEqual(
            baseline.compiled.get_compiled_memory_stats().alias_size_in_bytes, 0
        )
        self.check_steps(baseline, donated)

    def check_steps(self, baseline, donated):
        original = sample(baseline)
        batch = {k: original[k] for k in ("tokens", "segments", "weights")}
        state = original
        other = original
        self.assertGreater(
            donated.compiled.get_compiled_memory_stats().alias_size_in_bytes, 0
        )
        for _ in range(2):
            expected = baseline(state)
            args = donated.place(other)
            got = dict(
                zip(
                    (p.name for p in donated.outputs),
                    donated.execute(args),
                    strict=True,
                )
            )
            jax.block_until_ready(got)
            for buf, p in zip(args, donated.inputs, strict=True):
                self.assertEqual(buf.is_deleted(), p.name not in batch)
            for k, value in expected.items():
                np.testing.assert_allclose(
                    got[k], value, atol=1e-5, rtol=1e-5, err_msg=k, equal_nan=False
                )
            state = {k: expected[k] for k in original.keys() - batch.keys()} | batch
            other = {k: got[k] for k in original.keys() - batch.keys()} | batch

    @unittest.skipUnless(
        jax.local_device_count() >= 2, "run with JAX_NUM_CPU_DEVICES=2 or more"
    )
    def test_sharded_donation(self):
        axes = [
            dict(name=k, size=2 if k == "samples" else 1)
            for k in ("replica_dcn", "samples", "context", "expert", "model")
        ]
        cfg = dict(axes=axes, batch_axis="samples", fsdp=True, compute="fp32")
        self.check_steps(
            jit("train", json.dumps(cfg)),
            jit("train", json.dumps(cfg | {"donate": True})),
        )

    def test_bf16_head_keeps_one_wide_dot(self):
        text = json.loads(emit("train", '{"precision":"HIGH"}'))["mlir"]
        dots = [line for line in text.splitlines() if "dot_general" in line]
        head = [op for op in dots if "-> tensor<2x8x32x" in op]
        self.assertEqual(len(head), 1)
        self.assertIn("bf16>) -> tensor<2x8x32xf32>", head[0])
        self.assertTrue(all("precision = [HIGH, HIGH]" in op for op in dots))

    def test_layer_loop_matches_unrolled_gradients_and_updates(self):
        # With beta1 and clipping zero, the returned first moment is the raw gradient.
        for depth, count in [(1, 1), (3, 2)]:
            config = dict(
                model=dict(layers=depth, batch=4),
                microbatches=count,
                compute="fp32",
                runtime_scale=True,
                optimizer=dict(clip=0.0, b1=0.0),
            )
            flat = jit("train", json.dumps(config))
            loop = jit("train", json.dumps(config | {"scan_layers": True}))
            feed = sample(flat)
            feed["qk_mult"] = np.asarray(0.87, np.float32)
            feed["segments"][..., 3:] = 1
            feed["tokens"][..., 1] = feed["tokens"][..., 0]
            feed["step"] = np.asarray(7, np.float32)

            def pack(data, name):
                if "model.layers." not in name:
                    return data[name]
                return np.stack(
                    [
                        data[name.replace("layers.", f"layers.{i}.")]
                        for i in range(depth)
                    ]
                )

            reference = flat(feed)
            actual = loop({p.name: pack(feed, p.name) for p in loop.inputs})
            for name, value in actual.items():
                np.testing.assert_allclose(
                    value,
                    pack(reference, name),
                    atol=2e-6,
                    rtol=2e-5,
                    equal_nan=False,
                    err_msg=name,
                )
            self.assertTrue(
                np.all(
                    np.linalg.norm(
                        actual["mu/model.layers.self_attn.q_proj.weight"], axis=(1, 2)
                    )
                    > 0
                )
            )

    def test_accumulate_before_clipping(self):
        cfg = dict(compute="fp32", optimizer=dict(clip=0.1))
        fused = jit("train", json.dumps(cfg))
        split = jit("train", json.dumps(cfg | {"microbatches": 2}))
        feed = sample(fused)
        feed["weights"][:, -1] = 0
        feed["step"] = np.array(7, np.float32)
        expected = fused(feed)
        self.assertGreater(float(expected["grad_norm"]), 0.1)
        grouped = {
            k: v.reshape(2, 1, -1) if k in ("tokens", "segments", "weights") else v
            for k, v in feed.items()
        }
        actual = split(grouped)
        for key, value in expected.items():
            np.testing.assert_allclose(
                actual[key], value, rtol=2e-5, atol=2e-6, equal_nan=False, err_msg=key
            )

        # Grug averages per-microbatch means. Scaling a single slice's token
        # weights preserves that slice's mean and changes the unsplit objective.
        grouped["weights"] = grouped["weights"].copy()
        grouped["weights"][0] *= 0.25
        weighted = split(grouped)
        np.testing.assert_allclose(weighted["loss"], actual["loss"], atol=1e-6)
        np.testing.assert_allclose(
            weighted["grad_norm"], actual["grad_norm"], atol=1e-6
        )
        feed["weights"] = grouped["weights"].reshape(2, -1)
        self.assertGreater(abs(float(fused(feed)["loss"] - weighted["loss"])), 1e-4)

    def test_vanilla_loss_crosses_a_segment_boundary(self):
        model = dict(
            batch=1, length=4, vocab=4, width=4, hidden=4, layers=1, heads=1, kv_heads=1
        )
        fn = jit("train", json.dumps(dict(model=model, compute="fp32", z_loss=0.02)))
        feed = {p.name: np.zeros(p.shape, np.float32) for p in fn.inputs}
        for key in feed:
            if "norm" in key and not key.startswith(("mu/", "nu/")):
                feed[key].fill(1.0)
        feed["model.embed_tokens.weight"] = np.eye(4, dtype=np.float32)
        feed["lm_head.weight"] = np.eye(4, dtype=np.float32)
        feed["tokens"] = np.array([[0, 1, 1, 3]], np.int32)
        feed["segments"] = np.array([[0, 0, 1, 1]], np.int32)
        feed["weights"] = np.array([[0, 1, 0, 0]], np.float32)
        result = fn(feed)
        value = 1.0
        for _ in range(2):
            value /= np.sqrt(value * value / 4 + 1e-5)
        log_z = np.log(np.exp(value) + 3)
        np.testing.assert_allclose(
            result["loss"], log_z - value + 0.02 * log_z**2, atol=1e-6
        )
        np.testing.assert_array_equal(result["lm_head.weight"], feed["lm_head.weight"])
        self.assertGreater(float(np.linalg.norm(result["mu/lm_head.weight"])), 0)

    def test_cosine_and_decay_mask(self):
        fn = jit("train", '{"compute":"fp32"}')
        feed = sample(fn)
        feed["weights"].fill(0)
        peak = 0.002287682214301563
        for index in (0, 1, 7, 360, 719, 720):
            feed["step"] = np.array(index, np.float32)
            result = fn(feed)
            scale = (
                index / 7
                if index < 7
                else 0.1 + 0.45 * (1 + np.cos(np.pi * (index - 7) / 713))
            )
            np.testing.assert_allclose(result["lr"], peak * scale, rtol=1e-6)
            np.testing.assert_array_equal(
                result["model.norm.weight"], feed["model.norm.weight"]
            )
            name = "model.embed_tokens.weight"
            np.testing.assert_allclose(
                result[name], feed[name] * (1 - 0.1 * peak * scale), rtol=2e-7
            )

    def test_output_projection_transpose_precision(self):
        module = json.loads(emit("train", '{"head_backward":"compute"}'))["mlir"]
        backward = [
            op
            for op in module.splitlines()
            if "dot_general" in op and "(tensor<2x8x32xbf16>" in op
        ]
        self.assertEqual(len(backward), 2)
        self.assertTrue(
            all("xbf16>) -> tensor<" in op and op.endswith("xf32>") for op in backward)
        )
