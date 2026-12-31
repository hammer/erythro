"""Check end-to-end sparse decoder gradients against an exhaustive dense oracle."""

import json
import unittest

import jax
import numpy as np

from host import jit
from standalone import batch, initial_state, parameters


def exhaustive(weights, tokens, k):
    """Score one layer with attention disabled, evaluating every expert in FP64."""

    def rms(x, name):
        return (
            x
            * weights[name + ".weight"]
            / np.sqrt(np.mean(x**2, -1, keepdims=True) + 1.0e-5)
        )

    def project(name):
        matrix = weights["model.layers.0.mlp.experts." + name + "_proj.weight"]
        return np.einsum("btd,ehd->bteh", x, matrix)

    residual = rms(weights["model.embed_tokens.weight"][tokens], "model.embed_norm")
    x = rms(residual, "model.layers.0.post_attention_layernorm")
    logits = x @ weights["model.layers.0.mlp.router.weight"].T
    routes = np.argsort(-logits, axis=-1, stable=True)[..., :k]
    mask = np.zeros_like(logits)
    np.put_along_axis(mask, routes, 1.0, axis=-1)
    scores = mask / (1.0 + np.exp(-logits))
    if k > 1:
        scores /= scores.sum(-1, keepdims=True) + 1.0e-9
    gate = project("gate")
    hidden = gate / (1.0 + np.exp(-gate)) * project("up")
    down = weights["model.layers.0.mlp.experts.down_proj.weight"]
    mixed = np.einsum("bte,bteh,edh->btd", scores, hidden, down)
    y = rms(residual + mixed, "model.norm")[:, :-1] @ weights["lm_head.weight"].T
    labels = np.take_along_axis(y, tokens[:, 1:, None], axis=-1)
    loss = np.logaddexp.reduce(y, axis=-1) - labels[..., 0]
    return loss.mean(), routes


def numerical_gradient(weights, tokens, k, name):
    """Use a perturbation smaller than the router margins in this fixture."""
    matrix = weights[name]
    result = np.empty_like(matrix)
    epsilon = 1.0e-5
    for index in np.ndindex(matrix.shape):
        original = matrix[index]
        matrix[index] = original + epsilon
        plus = exhaustive(weights, tokens, k)[0]
        matrix[index] = original - epsilon
        minus = exhaustive(weights, tokens, k)[0]
        matrix[index] = original
        result[index] = (plus - minus) / (2 * epsilon)
    return result


class MoeTests(unittest.TestCase):
    def test_selected_experts_match_exhaustive_loss_and_gradients(self):
        tokens = np.array([[1, 1, 5, 1], [3, 5, 5, 3]], np.int32)
        for k in (1, 2):
            model = dict(
                width=4,
                hidden=3,
                heads=2,
                kv_heads=1,
                layers=1,
                length=4,
                vocab=8,
                variants=dict(moe_experts=4, moe_top_k=k),
            )
            # Zero b1 and clip expose raw gradients in Adam's first moment.
            spec = json.dumps(
                dict(
                    model=model,
                    compute="fp32",
                    audit=True,
                    z_loss=0,
                    optimizer=dict(clip=0, b1=0, warmup=0),
                )
            )
            train = jit("train", spec, strict=True)
            state = initial_state(train, seed=17, scan=False)
            state["model.layers.0.self_attn.o_proj.weight"].fill(0)
            params = parameters(state, False)
            weights = {name: value.astype(np.float64) for name, value in params.items()}
            expected, routes = exhaustive(weights, tokens, k)
            score = jit("score", spec, strict=True)(params | batch(tokens))
            step = train(state | batch(tokens))
            for result in (score, step):
                np.testing.assert_allclose(result["loss"], expected, rtol=1e-6)
            np.testing.assert_array_equal(score["model.layers.0.mlp.routes"], routes)
            np.testing.assert_array_equal(
                score["model.layers.0.mlp.counts"],
                np.bincount(routes.ravel(), minlength=4),
            )
            for name in weights:
                if ".mlp." in name or name == "model.embed_tokens.weight":
                    np.testing.assert_allclose(
                        step["mu/" + name],
                        numerical_gradient(weights, tokens, k, name),
                        rtol=2e-5,
                        atol=5e-7,
                        equal_nan=False,
                        err_msg=f"k={k} {name}",
                    )

    def test_scanned_experts_match_flat_backpropagation(self):
        config = dict(
            compute="fp32",
            model=dict(batch=4, hidden=6, variants=dict(moe_experts=3, moe_top_k=2)),
            optimizer=dict(clip=0, b1=0, warmup=0),
        )
        tokens = np.arange(32, dtype=np.int32).reshape(4, 8)
        flat = jit("train", json.dumps(config))
        reference = flat(initial_state(flat, 31, False) | batch(tokens))
        # Three experts cannot be divided evenly between two devices. FSDP
        # partitions their width instead, even inside the layer scan.
        if jax.local_device_count("cpu") >= 2:
            config.update(axes=[dict(name="data", size=2)], fsdp=True)
        loop = jit("train", json.dumps(config | dict(scan_layers=True, microbatches=2)))
        result = loop(initial_state(loop, 31, True) | batch(tokens, 2))
        np.testing.assert_allclose(result["loss"], reference["loss"], rtol=1e-6)
        for part in (
            "router",
            "experts.gate_proj",
            "experts.up_proj",
            "experts.down_proj",
        ):
            key = f"mu/model.layers.mlp.{part}.weight"
            expected = np.stack(
                [reference[key.replace("layers.", f"layers.{i}.")] for i in range(2)]
            )
            np.testing.assert_allclose(
                result[key],
                expected,
                rtol=2e-5,
                atol=2e-6,
                equal_nan=False,
                err_msg=key,
            )

    def test_shared_branch_can_reproduce_a_dense_model(self):
        cfg = dict(
            compute="fp32", audit=True, z_loss=0, optimizer=dict(clip=0, b1=0, warmup=0)
        )
        model = dict(hidden=6)
        data = batch(np.arange(16, dtype=np.int32).reshape(2, 8))
        dense = jit("train", json.dumps(cfg | dict(model=model)))
        base = initial_state(dense, 11, False)
        expected = dense(base | data)
        model["variants"] = dict(
            moe_experts=3, moe_top_k=2, moe_shared_hidden=6, moe_dense_layers=1
        )
        spec = json.dumps(cfg | dict(model=model))
        moe = jit("train", spec)
        state = initial_state(moe, 11, False)
        # Route every token to the same two experts and silence their outputs.
        # Matching the dense weights on the shared branch must restore the loss.
        path = "model.layers.1.mlp"
        state[path + ".router.weight"].fill(0)
        state[path + ".experts.down_proj.weight"].fill(0)
        for name in state:
            if ".shared." in name:
                state[name] = base[name.replace(".shared.", ".")]
        score = jit("score", spec)(parameters(state, False) | data)
        np.testing.assert_array_equal(score[path + ".counts"], [16, 16, 0])
        np.testing.assert_allclose(score["loss"], expected["loss"], rtol=1e-6)
        actual = moe(state | data)
        for part in ("gate", "up", "down"):
            name = f"mu/{path}.shared.{part}_proj.weight"
            np.testing.assert_allclose(
                actual[name],
                expected[name.replace(".shared.", ".")],
                rtol=2e-5,
                atol=2e-6,
                equal_nan=False,
                err_msg=name,
            )

    def test_hyperball_preserves_each_expert_matrix_norm_across_scanned_layers(self):
        name = "model.layers.mlp.experts.gate_proj.weight"
        shape = (2, 3, 6, 4)
        spec = dict(
            params=[dict(name=name, shape=shape)],
            optimizer=dict(
                lr=0.05, warmup=0, clip=0, decay=0, hyperball=dict(adam_lr=0.001)
            ),
        )
        rng = np.random.default_rng(42)
        weights = rng.normal(size=shape).astype(np.float32)
        data = {
            name: weights,
            "grad/" + name: rng.normal(size=shape).astype(np.float32),
            "mu/" + name: np.zeros_like(weights),
            "step": np.array(0, np.float32),
        }
        result = jit("hyperball", json.dumps(spec))(data)
        self.assertGreater(np.linalg.norm(result[name] - weights), 0.0)
        np.testing.assert_allclose(
            np.linalg.norm(result[name], axis=(-2, -1)),
            np.linalg.norm(weights, axis=(-2, -1)),
            rtol=1e-6,
        )
