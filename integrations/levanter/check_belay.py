"""Build synthetic Levanter caches or check a tiny paired restart and evaluation."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from experiments.datasets.paloma import _PALOMA_SUBSETS
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.store.cache import CacheMetadata, SerialCacheWriter
from levanter.tokenizers import load_tokenizer
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast


def build_fixture(root, vocab_size=32, length=16, splits=("a", "b")):
    vocab = {str(i): i for i in range(vocab_size)}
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
    files = [(f"{name}/validation", 8 * (1 + i % 2)) for i, name in enumerate(splits)]
    for path, rows in [("train", 2048), *files]:
        with SerialCacheWriter(
            str(root / path), processor.output_exemplar, metadata=metadata
        ) as writer:
            tokens = rng.integers(0, vocab_size, size=(rows, length), dtype=np.int32)
            tokens[:, length // 2] = 0
            writer.write_batch([dict(input_ids=row) for row in tokens])


def run(root, steps, save, modes, *extra):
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
        *modes,
        *extra,
    ]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    return [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-d512-fixture",
        type=Path,
        metavar="DIR",
        help="write a short synthetic cache for full-scale testing to a new directory and exit",
    )
    parser.add_argument(
        "--scan-layers",
        action="store_true",
        help="check the layer loops with a runtime scalar",
    )
    parser.add_argument(
        "--linked",
        action="store_true",
        help="exercise a three-layer linked loss, embedding and attention",
    )
    parser.add_argument(
        "--paloma-fixture",
        action="store_true",
        help="test full split coverage on random toy tokens",
    )
    args = parser.parse_args()
    modes = (
        ["--scan-layers", "--runtime-scale", "--qk-mult", "0.87"]
        if args.scan_layers
        else []
    )
    if args.linked:
        modes.extend(
            ["--layers", "3", "--link-loss", "--link-embedding", "--link-attention"]
        )
    root = args.write_d512_fixture
    if root is not None:
        root.mkdir(parents=True)
        build_fixture(root, vocab_size=16384, length=4096)
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        suite = "paloma" if args.paloma_fixture else "toy"
        names = list(_PALOMA_SUBSETS) if args.paloma_fixture else ["a", "b"]
        labels = [f"{suite}/{name}" for name in names]
        build_fixture(root, splits=names)
        evaluation = ["--require-paloma"] if args.paloma_fixture else []
        for label, name in zip(labels, names, strict=True):
            evaluation.extend(["--eval-cache", f"{label}={root / name}"])
        complete = run(
            root,
            8,
            "whole.npz",
            modes,
            *evaluation,
        )
        run(root, 4, "half.npz", modes)
        run(root, 4, "restarted.npz", modes, "--resume", str(root / "half.npz"))
        with (
            np.load(root / "whole.npz", allow_pickle=False) as whole,
            np.load(root / "restarted.npz", allow_pickle=False) as resumed,
        ):
            if whole.files != resumed.files:
                raise ValueError("restart changed checkpoint schema")
            for key in whole.files:
                np.testing.assert_array_equal(whole[key], resumed[key], err_msg=key)
        scores = {r["impl"]: r["validation"] for r in complete if "validation" in r}
        for metric in (f"eval/{suite}/macro_loss", f"eval/{suite}/macro_bpb"):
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
