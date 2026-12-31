"""Local interoperability test for native DeepSeek-V2 safetensors.

Requires the dependencies of check_deepseek.py, plus Transformers 4.57.3
and safetensors. Uses a locally trained model and never downloads weights.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import DeepseekV2ForCausalLM

from artifact import emit
from check_deepseek import HEMAX, TINY
from direct import Executable


def train(root, plugin, recipe, *, reject=None):
    out = subprocess.run(
        [HEMAX, "train", plugin, json.dumps(recipe)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if reject is not None:
        assert out.returncode and reject in out.stderr, out
        return None
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)["runs"][0]


def verify_export(plugin, recipe, state, tokens, loss):
    """Cross-check HF logits and native scoring on the same held-out rows."""
    b, s = tokens.shape
    feed = dict(
        tokens=tokens.numpy().astype(np.int32),
        segments=np.zeros((b, s - 1), np.int32),
        weights=np.ones((b, s - 1), np.float32),
    )
    cfg = recipe["training"] | {"audit": True}
    weights = {k: v.numpy() for k, v in state.state_dict().items()}
    with Executable(json.loads(emit("score", json.dumps(cfg))), plugin) as score:
        for p in score.inputs:
            if p.name in feed:
                continue
            if ".experts." in p.name:
                feed[p.name] = np.stack(
                    [
                        weights[p.name.replace(".experts.", f".experts.{i}.")]
                        for i in range(p.shape[0])
                    ]
                )
            else:
                feed[p.name] = weights[p.name]
        got = score(feed)
    with torch.no_grad():
        logits = state(tokens[:, :-1], use_cache=False).logits
    np.testing.assert_allclose(got["logits"], logits.numpy(), rtol=2e-5, atol=2e-6)
    ce = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    np.testing.assert_allclose(loss, ce.item(), rtol=0, atol=2e-6)
    return float(np.max(np.abs(got["logits"] - logits.numpy())))


def verify(root, plugin):
    recipe = json.loads(TINY.read_text())
    files = ["train.bin", "held.bin"]
    for offset, name in enumerate(files):
        with (root / name).open("wb") as fp:
            np.save(fp, np.arange(65, dtype="<u4") % 32 + 32 * offset)
            np.save(fp, np.array([65], dtype="<u8"))
    recipe["trial"]["files"] = files
    original = train(root, plugin, recipe | {"export_hf": "hf"})
    model, info = DeepseekV2ForCausalLM.from_pretrained(
        root / "hf",
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
    )
    assert not any(info.values()), info
    assert model.config.moe_layer_freq == 1 and model.config.scoring_func == "softmax"
    tokens = torch.arange(32, 49).unfold(0, 9, 8)
    error = verify_export(plugin, recipe, model, tokens, original["loss"])
    recipe["trial"]["initial_weights"] = "hf"
    restored = train(root, plugin, recipe | {"checkpoint": "warm", "stop_after": 2})
    assert restored["initial_loss"] == original["loss"]
    model.save_pretrained(root / "shards", max_shard_size="5KB")
    recipe["trial"]["initial_weights"] = "shards"
    resumed = train(root, plugin, recipe | {"resume": "warm"})
    assert restored["loss"] == resumed["initial_loss"]
    assert resumed["loss"] == train(root, plugin, recipe)["loss"]

    # Resharding works. Changing the values while keeping the shapes must
    # invalidate the restart, including when the source directory is reused.
    recipe["trial"]["initial_weights"] = "hf"
    weights = model.state_dict()
    path = root / "hf/model.safetensors"
    weights["lm_head.weight"][0, 0] += 1
    save_file(weights, path)
    train(root, plugin, recipe | {"resume": "warm"}, reject="incompatible checkpoint")
    del weights["model.layers.1.mlp.experts.7.up_proj.weight"]
    save_file(weights, path)
    train(root, plugin, recipe, reject="missing parameter")
    return dict(
        max_logit_error=error,
        resharded_resume="exact",
        changed="rejected",
        missing="rejected",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pjrt-dir", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    with TemporaryDirectory() as root:
        print(json.dumps(verify(Path(root), args.pjrt_dir.resolve())))


if __name__ == "__main__":
    main()
