"""Compare training instrumentation and router gradients with a float64 oracle."""

import json
import unittest

import numpy as np

from host import jit
from standalone import batch, initial_state, parameters
from test_moe import exhaustive

ROUTER = "model.layers.0.mlp.router.weight"
COEFFICIENT = 0.3


def reference(weights, tokens, k):
    """Use test_moe's full expert expansion and independently count assignments."""
    ce, ids = exhaustive(weights, tokens, k)
    # Zero attention output in this fixture leaves two normalizations before routing.
    x = weights["model.embed_tokens.weight"][tokens]
    for layer in ("model.embed_norm", "model.layers.0.post_attention_layernorm"):
        x = (
            x
            * weights[layer + ".weight"]
            / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5)
        )
    logits = x @ weights[ROUTER].T
    selected = np.take_along_axis(logits, ids, axis=-1)
    gates = 1.0 / (1.0 + np.exp(-selected))
    if k > 1:
        gates /= gates.sum(-1, keepdims=True) + 1e-9
    # PithTrain MicroBatchLoadBalanceLoss uses all experts' probabilities.
    probabilities = np.exp(logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True))
    experts = logits.shape[-1]
    frequencies = np.bincount(ids.ravel(), minlength=experts) / ids.size
    balance = experts * np.dot(frequencies, probabilities.mean(axis=(0, 1)))
    return ce + COEFFICIENT * balance, ce, ids, gates


class TrainingRoutesTests(unittest.TestCase):
    def test_training_trace_and_auxiliary_loss(self):
        tokens = np.array([[1, 1, 5, 1], [3, 5, 5, 3]], np.int32)
        for k in (1, 2):
            with self.subTest(k=k):
                cfg = dict(
                    compute="fp32",
                    z_loss=0,
                    donate=True,
                    optimizer=dict(clip=0, b1=0, warmup=0),
                    model=dict(
                        width=4,
                        hidden=3,
                        heads=2,
                        kv_heads=1,
                        layers=1,
                        length=4,
                        vocab=8,
                        variants=dict(moe_experts=4, moe_top_k=k),
                    ),
                )
                train = jit("train", json.dumps(cfg), strict=True)
                state = initial_state(train, seed=17, scan=False)
                state["model.layers.0.self_attn.o_proj.weight"].fill(0)
                params = parameters(state, False)
                weights = {name: v.astype(np.float64) for name, v in params.items()}
                total, ce, ids, gates = reference(weights, tokens, k)
                feed = state | batch(tokens)
                baseline = train(feed)
                trace = jit(
                    "train", json.dumps(cfg | dict(trace_routes=True)), strict=True
                )(feed)
                for name, value in baseline.items():
                    np.testing.assert_array_equal(trace[name], value, err_msg=name)
                np.testing.assert_array_equal(trace["model.layers.0.mlp.routes"], ids)
                np.testing.assert_allclose(
                    trace["model.layers.0.mlp.gates"], gates, atol=1e-6
                )
                recipe = cfg | dict(balance=COEFFICIENT)
                balanced = jit("train", json.dumps(recipe), strict=True)(feed)
                np.testing.assert_allclose(balanced["loss"], total, rtol=1e-6)
                # With b1=clip=0 the first Adam moment exposes the raw gradient.
                router = weights[ROUTER]
                expected = np.empty_like(router)
                for index in np.ndindex(router.shape):
                    value = router[index]
                    router[index] = value + 1e-5
                    plus = reference(weights, tokens, k)[0]
                    router[index] = value - 1e-5
                    minus = reference(weights, tokens, k)[0]
                    router[index] = value
                    expected[index] = (plus - minus) / 2e-5
                np.testing.assert_allclose(
                    balanced["mu/" + ROUTER], expected, rtol=2e-5, atol=5e-7
                )
                if k == 2:
                    held = jit("score", json.dumps(recipe), strict=True)(
                        params | batch(tokens)
                    )
                    np.testing.assert_allclose(held["loss"], ce, rtol=1e-6)
                    micro = jit(
                        "train",
                        json.dumps(recipe | dict(microbatches=2)),
                        strict=True,
                    )
                    expected = np.mean(
                        [reference(weights, row[None, :], k)[0] for row in tokens]
                    )
                    actual = micro(state | batch(tokens, 2))
                    np.testing.assert_allclose(actual["loss"], expected, rtol=1e-6)
