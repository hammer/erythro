"""Verify KV-cached `hemax generate` parity against full-context decoding."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
HEMAX = ROOT / "hemax"

MINI_TOKENIZER = {
    "version": "1.0",
    "added_tokens": [
        {
            "id": 12,
            "content": "<|endoftext|>",
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
    ],
    "normalizer": None,
    "pre_tokenizer": {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": True,
    },
    "post_processor": {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    },
    "decoder": {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": False,
        "use_regex": False,
    },
    "model": {
        "type": "BPE",
        "vocab": {
            "a": 0,
            "b": 1,
            "c": 2,
            "\u0120": 3,
            "ab": 4,
            "bc": 5,
            "abc": 6,
            "<": 7,
            "|": 8,
            ">": 9,
            "e": 10,
            "nd": 11,
            "n": 13,
            "d": 14,
            "o": 15,
            "f": 16,
            "t": 17,
            "x": 18,
            "aa": 19,
            "aaaa": 20,
        },
        "merges": ["a b", "ab c", ["a", "a"], ["aa", "aa"]],
    },
}


def run_json(work: Path, *args: str) -> dict:
    proc = subprocess.run(
        [str(HEMAX), *args],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"hemax {args[:2]} failed: {proc.stderr}")
    return json.loads(proc.stdout)


def check_pair(work: Path, plugin: Path, recipe_path: Path, ckpt: Path, tok: Path, prompt: str, max_tokens: int, expect_cache: bool):
    base = [
        "generate",
        str(plugin),
        "--recipe",
        str(recipe_path),
        "--checkpoint",
        str(ckpt),
        "--tokenizer",
        str(tok),
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temperature",
        "0",
    ]
    cached = run_json(work, *base)
    uncached = run_json(work, *base, "--no-kv-cache")
    if cached["kv_cache"] is not expect_cache:
        raise AssertionError(f"expected kv_cache={expect_cache}, got {cached}")
    if uncached["kv_cache"] is not False:
        raise AssertionError(f"expected --no-kv-cache to disable cache, got {uncached}")
    for key in ("prompt_ids", "generated_ids", "completion", "text", "stopped_on_eos"):
        if cached[key] != uncached[key]:
            raise AssertionError(
                f"mismatch on {key} (prompt={prompt!r}, max_tokens={max_tokens}):\n"
                f"  cached={cached[key]!r}\n  uncached={uncached[key]!r}"
            )


def check(plugin: Path):
    with TemporaryDirectory() as root:
        work = Path(root)
        tok = work / "tokenizer.json"
        tok.write_text(json.dumps(MINI_TOKENIZER))

        # 1. Standard GQA decoder: within-context decode + overflow beyond ctx_len.
        gqa_recipe = {
            "training": {
                "compute": "fp32",
                "donate": True,
                "model": {
                    "batch": 2,
                    "length": 6,
                    "vocab": 32,
                    "width": 16,
                    "hidden": 24,
                    "layers": 2,
                    "heads": 4,
                    "kv_heads": 2,
                },
            },
            "trial": {"steps": 2, "seeds": [17]},
            "checkpoint": "gqa.ckpt",
        }
        gqa_path = work / "gqa.json"
        gqa_path.write_text(json.dumps(gqa_recipe))
        run_json(work, "train", str(plugin), str(gqa_path))
        check_pair(work, plugin, gqa_path, work / "gqa.ckpt", tok, "a b c", 3, True)
        check_pair(work, plugin, gqa_path, work / "gqa.ckpt", tok, "a b c", 6, True)

        # 2. Hybrid sliding-window + local/global + half-RoPE + QK-norm decoder.
        hybrid_recipe = {
            "training": {
                "compute": "fp32",
                "donate": True,
                "model": {
                    "batch": 2,
                    "length": 6,
                    "vocab": 32,
                    "width": 16,
                    "hidden": 24,
                    "layers": 4,
                    "heads": 4,
                    "kv_heads": 2,
                    "variants": {
                        "sliding_window": 3,
                        "global_every": 2,
                        "local_kv_heads": 1,
                        "rope_global_layers": False,
                        "rope_full_head": False,
                        "qk_norm": True,
                    },
                },
            },
            "trial": {"steps": 2, "seeds": [19]},
            "checkpoint": "hybrid.ckpt",
        }
        hybrid_path = work / "hybrid.json"
        hybrid_path.write_text(json.dumps(hybrid_recipe))
        run_json(work, "train", str(plugin), str(hybrid_path))
        check_pair(work, plugin, hybrid_path, work / "hybrid.ckpt", tok, "abc a", 4, True)

        # 3. Short-conv decoder cleanly falls back to uncached full-context decode.
        sconv_recipe = {
            "training": {
                "compute": "fp32",
                "donate": True,
                "model": {
                    "batch": 2,
                    "length": 6,
                    "vocab": 32,
                    "width": 16,
                    "hidden": 24,
                    "layers": 2,
                    "heads": 4,
                    "kv_heads": 2,
                    "variants": {"sconv_k": True},
                },
            },
            "trial": {"steps": 1, "seeds": [23]},
            "checkpoint": "sconv.ckpt",
        }
        sconv_path = work / "sconv.json"
        sconv_path.write_text(json.dumps(sconv_recipe))
        run_json(work, "train", str(plugin), str(sconv_path))
        check_pair(work, plugin, sconv_path, work / "sconv.ckpt", tok, "a b", 3, False)

    print("KV-cached generation parity checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    check(parser.parse_args().pjrt_dir.resolve(strict=True))
