"""Independent eager CPU oracle for Hemax's native DeepSeek-V2-Lite update.

Build the Blood executable, then run this file with --pjrt-dir .pjrt.
Requires PyTorch, NumPy and ml_dtypes. No downloaded weights or data.
The model equations follow mlc-ai/pith-train 23db182, including YaRN,
the unrenormalized softmax gate and the sequence-level auxiliary gradient.
"""

import argparse
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from artifact import ROOT, emit
from direct import Executable

TINY = ROOT / "examples/recipes/deepseek-tiny.json"
HEMAX = ROOT / "hemax"


def rotate(x):
    """Use complex multiplication on adjacent coordinate pairs."""
    _, length, _, width = x.shape
    frequencies = torch.arange(0, width, 2, dtype=torch.float32) / width
    base = 10000.0**frequencies

    def band(rotations):
        return (
            width * math.log(4096 / (2 * math.pi * rotations)) / (2 * math.log(10000))
        )

    low, high = math.floor(band(32)), math.ceil(band(1))
    ramp = torch.clamp((torch.arange(width // 2) - low) / (high - low), 0, 1)
    phase = torch.outer(
        torch.arange(length).float(), (1 - ramp) / base + ramp / (40 * base)
    )
    factors = torch.polar(torch.ones_like(phase), phase)
    pairs = torch.view_as_complex(x.contiguous().unflatten(-1, (-1, 2)))
    result = pairs * factors[None, :, None, :]
    return torch.cat([result.real, result.imag], dim=-1)


def reference(cfg, state, tokens, *, tied):
    """Read full unstacked projection names and evaluate every expert."""
    m = cfg["model"]
    edits, d = m["variants"], m["deepseek"]
    b, s, heads = m["batch"], m["length"], m["heads"]
    experts, k = edits["moe_experts"], edits["moe_top_k"]

    def w(name):
        return state[name + ".weight"]

    def norm(x, name):
        return F.rms_norm(x, (x.shape[-1],), w(name), eps=1e-6)

    def mlp(x, path, expert=None):
        def project(y, key):
            weight = w(path + "." + key + "_proj")
            return F.linear(y, weight if expert is None else weight[expert])

        return project(F.silu(project(x, "gate")) * project(x, "up"), "down")

    x = F.embedding(tokens[:, :-1], w("model.embed_tokens"))
    observations = {}
    auxiliary = 0
    for i in range(m["layers"]):
        path = f"model.layers.{i}."
        a = path + "self_attn."
        h = norm(x, path + "input_layernorm")
        q = F.linear(h, w(a + "q_proj")).view(b, s, heads, -1)
        qn, qr = q.split((d["qk_nope"], d["qk_rope"]), dim=-1)
        kv = F.linear(h, w(a + "kv_a_proj_with_mqa"))
        hidden, kr = kv.split((edits["mla_latent"], d["qk_rope"]), dim=-1)
        latent = norm(hidden, a + "kv_a_layernorm")
        up = F.linear(latent, w(a + "kv_b_proj")).view(b, s, heads, -1)
        kn, value = up.split((d["qk_nope"], d["value"]), dim=-1)
        query = torch.cat([qn, rotate(qr)], dim=-1)
        key = torch.cat([kn, rotate(kr.unsqueeze(2)).expand_as(qr)], dim=-1)
        context = F.scaled_dot_product_attention(
            *(z.transpose(1, 2) for z in (query, key, value)), is_causal=True
        )
        x = x + F.linear(context.transpose(1, 2).reshape(b, s, -1), w(a + "o_proj"))
        h = norm(x, path + "post_attention_layernorm")
        p = path + "mlp"
        if i < edits["moe_dense_layers"]:
            x = x + mlp(h, p)
            continue

        scores = F.linear(h, w(p + ".gate")).softmax(dim=-1)
        if tied:
            assert (scores.argmax(-1) == 0).all()
            ids = scores.argsort(dim=-1, descending=True, stable=True)[..., :k]
            raw = scores.gather(-1, ids)
        else:
            raw, ids = scores.topk(k, sorted=True)
        all_weights = torch.zeros_like(scores).scatter(-1, ids, raw)
        y = sum(
            all_weights[..., j, None] * mlp(h, p + ".experts", j)
            for j in range(experts)
        )
        x = x + (y + mlp(h, p + ".shared_experts"))
        fraction = F.one_hot(ids, experts).float().mean(dim=(1, 2))
        balance = (fraction * scores.mean(dim=1)).sum(dim=1).mean() * experts
        auxiliary += cfg["balance"] * balance
        observations.update(
            {
                p + ".raw_gates": raw,
                p + ".gates": raw / raw.sum(-1, keepdim=True),
                p + ".balance": balance,
                p + ".routes": ids,
            }
        )

    logits = F.linear(norm(x, "model.norm"), w("lm_head"))
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    (loss + auxiliary).backward()
    return observations | {"loss": loss, "logits": logits}


def compare(train, score, cfg, seed, *, tied=False):
    """Compare model state, logits and every pre-Adam gradient."""
    m = cfg["model"]
    b, length = m["batch"], m["length"]
    rng = np.random.default_rng(seed)
    state, feed = {}, {}
    for port in train.inputs:
        if port.name.startswith(("mu/", "nu/")) or port.name == "step":
            feed[port.name] = np.zeros(port.shape, np.float32)
        if not port.name.startswith(("model.", "lm_head.")):
            continue
        data = rng.standard_normal(port.shape, dtype=np.float32) * 0.09
        if port.name.endswith("norm.weight"):
            data += 1.0
        if tied and port.name.endswith(".mlp.gate.weight"):
            data.fill(0)
        feed[port.name] = data
        state[port.name] = torch.tensor(data, requires_grad=True)
    feed.update(
        tokens=rng.integers(m["vocab"], size=(b, length + 1), dtype=np.int32),
        segments=np.zeros((b, length), np.int32),
        weights=np.ones((b, length), np.float32),
    )
    before = score({q.name: feed[q.name] for q in score.inputs})
    got = train(feed)
    want = reference(
        cfg, state, torch.tensor(feed["tokens"], dtype=torch.long), tied=tied
    )
    for key, y in want.items():
        x = before[key] if key == "logits" else got[key]
        np.testing.assert_allclose(
            x, y.detach().numpy(), rtol=2e-5, atol=2e-6, err_msg=key
        )
    np.testing.assert_allclose(before["loss"], got["loss"], atol=2e-6, rtol=0)
    grads = torch.cat([v.grad.ravel() for v in state.values()]).numpy()
    actual = np.concatenate([got["mu/" + k].ravel() / 0.1 for k in state])
    np.testing.assert_allclose(actual, grads, rtol=2e-5, atol=2e-6)
    optimizer = torch.optim.Adam(state.values(), lr=cfg["optimizer"]["lr"])
    optimizer.step()
    for k, v in state.items():
        for name, expected in [
            (k, v),
            ("mu/" + k, optimizer.state[v]["exp_avg"]),
            ("nu/" + k, optimizer.state[v]["exp_avg_sq"]),
        ]:
            np.testing.assert_allclose(
                got[name], expected.detach().numpy(), rtol=2e-5, atol=2e-6, err_msg=name
            )
    return float(np.linalg.norm(actual - grads) / np.linalg.norm(grads))


def verify_resume(recipe, plugin):
    """Drive the actual native trainer on PithTrain-format packed DCLM rows."""
    with TemporaryDirectory() as root:
        for offset, name in [(0, "train.bin"), (32, "held.bin")]:
            with (Path(root) / name).open("wb") as f:
                np.save(f, np.arange(65, dtype="<u4") % 32 + offset)
                np.save(f, np.array([65], dtype="<u8"))
        data = recipe["trial"] | {"files": ["train.bin", "held.bin"]}

        def run(name, **kwargs):
            training = recipe["training"] | {"audit": True} | kwargs.pop("training", {})
            spec = dict(training=training, trial=data, checkpoint=name, **kwargs)
            return json.loads(
                subprocess.check_output(
                    [HEMAX, "train", plugin, json.dumps(spec)], cwd=root
                )
            )["runs"][0]

        full = run("full")
        first = run("partial", stop_after=2)
        rest = run("resumed", resume="partial")
        assert first["loss"] == rest["initial_loss"]
        assert full["loss"] == rest["loss"]
        assert (Path(root) / "full").read_bytes() == (
            Path(root) / "resumed"
        ).read_bytes()
        streamed = run("micro", training={"microbatches": 2})
        for metric in ["initial_loss", "loss"]:
            np.testing.assert_allclose(
                streamed[metric], full[metric], atol=2e-6, rtol=0
            )
        assert streamed["expert_counts"] == full["expert_counts"]
        assert sum(full["expert_counts"]["model.layers.1.mlp.counts"]) == 2 * 8 * 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pjrt-dir", type=Path, required=True)
    args = ap.parse_args()
    plugin = args.pjrt_dir.resolve()
    recipe = json.loads(TINY.read_text())
    cfg = recipe["training"] | {"audit": True, "trace_routes": True}
    cfg["optimizer"] = cfg["optimizer"] | {"clip": 0.0}
    torch.set_num_threads(1)
    param = json.dumps(cfg)
    with (
        Executable(json.loads(emit("train", param)), plugin) as train,
        Executable(json.loads(emit("score", param)), plugin) as score,
    ):
        errors = [compare(train, score, cfg, seed) for seed in range(11, 14)]
        errors.append(compare(train, score, cfg, 14, tied=True))
    verify_resume(recipe, plugin)
    print(json.dumps(dict(max_relative_gradient_error=max(errors), resume="exact")))


if __name__ == "__main__":
    main()
