"""Compare the distributed expert block to a local FP64 model and finite differences."""

import unittest

import jax
from ml_dtypes import bfloat16
import numpy as np

from experts import routed_mlp
from host import Runtime, load_module


def _example(ids, activation):
    rng = np.random.default_rng(174)
    tokens = len(ids)
    router = np.zeros((tokens, 4), np.float32)
    np.put_along_axis(router, ids, np.array([2, 1], np.float32), axis=1)
    return dict(
        x=np.eye(tokens, dtype=np.float32),
        router=router,
        bias=np.array([0.2, -0.2, 0.1, 0.0], np.float32),
        gate_up=rng.normal(
            0, 0.3, (4, tokens, 6 if activation == "swiglu" else 3)
        ).astype(np.float32),
        down=rng.normal(0, 0.3, (4, 3, tokens)).astype(np.float32),
        cot=rng.normal(0, 0.3, (tokens, tokens)).astype(np.float32),
    )


def _forward(feed, ids, keep):
    # Each fixture has a strict top-two margin. Finite differences leave both
    # discrete selections and capacity decisions unchanged.
    x = feed["x"]
    logits = np.take_along_axis(x @ feed["router"], ids, axis=1)
    weights = 1.0 / (1.0 + np.exp(-logits))
    weights *= 2.5 / (weights.sum(axis=1, keepdims=True) + 1e-9)
    h = np.einsum("tw,tkwh->tkh", x, feed["gate_up"][ids])
    if h.shape[-1] == feed["down"].shape[1]:
        h = np.square(np.maximum(h, 0))
    else:
        gate, up = np.split(h, 2, axis=-1)
        h = up * gate / (1.0 + np.exp(-gate))
    y = np.einsum("tkh,tkhw->tkw", h, feed["down"][ids])
    return (y * (weights * keep)[..., None]).sum(axis=1)


def _gradient(feed, key, ids, keep):
    param = feed[key]
    grad = np.empty_like(param)
    epsilon = 1e-6
    for index in np.ndindex(param.shape):
        value = param[index]
        param[index] = value + epsilon
        plus = _forward(feed, ids, keep)
        param[index] = value - epsilon
        minus = _forward(feed, ids, keep)
        param[index] = value
        grad[index] = ((plus - minus) * feed["cot"]).sum() / (2 * epsilon)
    return grad


@unittest.skipUnless(jax.local_device_count("cpu") >= 2, "use JAX_NUM_CPU_DEVICES=2")
class ExpertParallelTests(unittest.TestCase):
    def test_dispatch_pullback_and_adam(self):
        runtime = Runtime()
        # Two senders each offer four tokens to four experts. Each sender has
        # four slots per destination, and each expert can receive four rows.
        balanced = np.array([(0, 2), (1, 3), (2, 0), (3, 1)] * 2)
        skewed = np.array([(0, 2), (0, 1), (0, 3), (1, 2)] * 2)
        # Each sender's row 3 loses expert 1 at dispatch. For expert 0 the
        # round-robin receiver keeps rows 0 and 1 of each sender, dropping 2.
        keep = np.array([(1, 1), (1, 1), (0, 1), (0, 1)] * 2, bool)
        params = ("router", "gate_up", "down")
        optimizer = dict(
            lr=0.01, b1=0.9, b2=0.95, eps=1e-5, decay=0.1, clip=0, warmup=0, min_ratio=1
        )
        for activation in ("swiglu", "relu2"):
            block = routed_mlp(
                runtime,
                devices=2,
                tokens=8,
                experts=4,
                k=2,
                width=8,
                hidden=3,
                capacity_factor=1.0,
                activation=activation,
                optimizer=optimizer,
            )
            step = load_module(block, runtime, strict=True)
            for ids, accepted in ((balanced, np.ones_like(keep)), (skewed, keep)):
                with self.subTest(activation=activation, dropped=(~accepted).sum()):
                    feed = _example(ids, activation)
                    data = {
                        name: value.astype(np.float64) for name, value in feed.items()
                    }
                    feed["step"] = np.array(0, np.float32)
                    for moment in ("mu", "nu"):
                        for name in params:
                            feed[f"{moment}/{name}"] = np.zeros_like(feed[name])
                    result = step(feed)
                    self.assertEqual(
                        result["gate_up"].addressable_shards[0].data.shape[0], 2
                    )
                    got = jax.device_get(result)
                    np.testing.assert_array_equal(got["routes"], ids)
                    np.testing.assert_array_equal(
                        got["counts"], np.bincount(ids.ravel())
                    )
                    self.assertEqual(got["dropped"], (~accepted).sum())
                    np.testing.assert_allclose(
                        got["output"], _forward(data, ids, accepted), atol=1e-6
                    )
                    for name in ("x", *params):
                        expected = _gradient(data, name, ids, accepted)
                        np.testing.assert_allclose(
                            got["d" + name], expected, atol=1e-6, err_msg=name
                        )
                        if name in params:
                            update = expected / (np.abs(expected) + optimizer["eps"])
                            after = data[name] - optimizer["lr"] * (
                                update + optimizer["decay"] * data[name]
                            )
                            np.testing.assert_allclose(
                                got[name], after, atol=1e-6, err_msg=name
                            )

    def test_bf16_input_pullback_retains_small_routes(self):
        # The first four experts get weight 0.625 each. Their derivatives
        # contribute [1280, 1.25, -1280, 1.25]. Summing in BF16 lost 1.25.
        runtime = Runtime()
        spec = routed_mlp(
            runtime,
            devices=2,
            tokens=2,
            experts=8,
            k=4,
            width=1,
            hidden=1,
            capacity_factor=2.0,
            activation="relu2",
            compute="bf16",
        )
        step = load_module(spec, runtime, strict=True)
        x = np.ones((2, 1), bfloat16)
        result = step(
            dict(
                x=x,
                cot=x,
                router=np.zeros((1, 8), bfloat16),
                bias=np.arange(8, 0, -1, dtype=np.float32),
                gate_up=np.ones((8, 1, 1), bfloat16),
                down=np.array([1024, 1, -1024, 1, 0, 0, 0, 0], bfloat16).reshape(
                    8, 1, 1
                ),
            )
        )
        np.testing.assert_array_equal(result["output"], np.full_like(x, 1.25))
        np.testing.assert_array_equal(result["dx"], np.full_like(x, 2.5))
