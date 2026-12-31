"""Standalone QB checks on CPU with independent histogram and gradient controls."""

import json
import unittest

import jax
import numpy as np

from host import jit


def reference(logits, bias, cot):
    k = cot.shape[1]
    biased = logits + bias
    order = np.argsort(-biased, axis=1, stable=True)
    ids = order[:, :k]
    margins = logits - np.take_along_axis(biased, order[:, k : k + 1], axis=1)
    lo, hi = margins.min(), margins.max()
    width = max(hi - lo, 1.0e-6) / np.float32(10_000)
    rank = np.float32(len(logits) * k / len(bias))
    beta = []
    for col in margins.T:
        bins = np.clip(((col - lo) / width).astype(int), 0, 9999)
        counts = np.bincount(bins, minlength=10_000)
        cumulative = counts[::-1].cumsum()[::-1]
        i = np.flatnonzero(cumulative >= rank)[-1]
        beta.append(lo + width * (i + (cumulative[i] - rank) / counts[i]))
    sigmoid = 1.0 / (1 + np.exp(-np.take_along_axis(logits, ids, axis=1)))
    denom = sigmoid.sum(axis=1, keepdims=True) + 1.0e-9
    weights = 2.5 * sigmoid / denom
    scale = (cot * sigmoid).sum(axis=1, keepdims=True) / denom
    ds = (cot - scale) * sigmoid * (1 - sigmoid) * 2.5 / denom
    grads = np.zeros_like(logits)
    np.put_along_axis(grads, ids, ds, axis=1)
    counts = np.bincount(ids.ravel(), minlength=len(bias))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    load = len(bias) * (counts / len(logits)) @ probs.mean(axis=0)
    return dict(
        counts=counts,
        load=load,
        bias=-np.array(beta),
        min=lo,
        max=hi,
        routes=ids,
        weights=weights,
        dlogits=grads,
    )


class RouterTests(unittest.TestCase):
    def test_routing_carries_global_bias_between_batches(self):
        devices = min(8, jax.local_device_count("cpu"))
        tokens = 7 * devices
        config = dict(tokens=tokens, experts=6, k=2, devices=devices)
        fn = jit("router", json.dumps(config))
        rng = np.random.default_rng(17)
        bias = np.zeros(6, np.float32)
        for step in range(4):
            logits = rng.normal(size=(tokens, 6)).astype(np.float32)
            if step == 0:
                logits.fill(0)
            elif step == 1:
                logits[0, 0] = -31
                logits[-1, 5] = 11
            cot = rng.normal(size=(tokens, 2)).astype(np.float32)
            expected = reference(logits, np.asarray(bias), cot)
            got = fn(dict(logits=logits, bias=bias, cot=cot))
            for name, target in expected.items():
                np.testing.assert_allclose(
                    got[name],
                    target,
                    rtol=1e-5,
                    atol=1e-5,
                    equal_nan=False,
                    err_msg=name,
                )
            bias = got["bias"]
