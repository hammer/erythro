"""Exercise local cache loading, paired restart and validation on one CPU device."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.store.cache import CacheMetadata, SerialCacheWriter
from levanter.tokenizers import load_tokenizer
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast


def build_fixture(root):
    vocab = {str(i): i for i in range(32)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="2"))
    wrapper = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="2", bos_token="1", eos_token="0", pad_token="3"
    )
    wrapper.save_pretrained(root / "tokenizer")
    processor = TextLmDatasetFormat().build_preprocessor(
        load_tokenizer(str(root / "tokenizer"))
    )
    metadata = CacheMetadata(preprocessor_metadata=processor.metadata)
    rng = np.random.default_rng(31)
    for path, rows in (("train", 2048), ("a/validation", 4), ("b/validation", 8)):
        with SerialCacheWriter(
            str(root / path), processor.output_exemplar, metadata=metadata
        ) as writer:
            writer.write_batch(
                [
                    dict(input_ids=rng.integers(0, 32, size=16, dtype=np.int32))
                    for _ in range(rows)
                ]
            )


def run(root, steps, save, *extra):
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("belay.py")),
        "--tiny",
        "--compute",
        "fp32",
        "--batch",
        "2",
        "--steps",
        str(steps),
        "--warmup",
        "1",
        "--tokenizer",
        str(root / "tokenizer"),
        "--train-cache",
        str(root / "train"),
        "--save",
        str(root / save),
        *extra,
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    return [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        build_fixture(root)
        complete = run(
            root,
            8,
            "whole.npz",
            "--eval-cache",
            f"toy/a={root}/a",
            "--eval-cache",
            f"toy/b={root}/b",
        )
        run(root, 4, "half.npz")
        run(root, 4, "restarted.npz", "--resume", str(root / "half.npz"))
        with (
            np.load(root / "whole.npz", allow_pickle=False) as whole,
            np.load(root / "restarted.npz", allow_pickle=False) as resumed,
        ):
            if whole.files != resumed.files:
                raise ValueError("restart changed checkpoint schema")
            for key in whole.files:
                np.testing.assert_array_equal(whole[key], resumed[key], err_msg=key)
        scores = {r["impl"]: r["validation"] for r in complete if "validation" in r}
        for metric in ("eval/toy/macro_loss", "eval/toy/macro_bpb"):
            np.testing.assert_allclose(
                scores["erythro"][metric],
                scores["jax"][metric],
                atol=1e-6,
                rtol=1e-6,
                equal_nan=False,
                err_msg=metric,
            )
        print("Both checkpoints reproduced exactly. Synthetic validation passed.")


if __name__ == "__main__":
    main()
