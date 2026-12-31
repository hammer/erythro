"""Exercise the local DCLM packer with a synthetic tokenizer and mixed source files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zstandard as zstd
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from prepare_dclm import prepare


def fixture(root):
    # Use the released special-token indices, without downloading a vocabulary.
    vocab = {str(i): i for i in range(100000)}
    vocab.update({"<begin>": 100000, "<end>": 100001})
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="0"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<begin> $A", special_tokens=[("<begin>", 100000)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<begin>", eos_token="<end>"
    )
    tokenizer.save_pretrained(root)
    return tokenizer


def check_file(path, tokenizer, documents):
    tokens = []
    splits = []
    for doc in documents:
        tokens.extend(tokenizer.encode(doc))
        tokens.append(tokenizer.eos_token_id)
        splits.append(len(tokens))
    with path.open("rb") as fp:
        ids = np.load(fp, allow_pickle=False)
        boundaries = np.load(fp, allow_pickle=False)
        assert not fp.read(1)
    np.testing.assert_array_equal(ids, np.asarray(tokens, dtype="<u4"), strict=True)
    np.testing.assert_array_equal(
        boundaries, np.asarray(splits, dtype="<u8"), strict=True
    )


def records(documents):
    return "".join(json.dumps({"text": doc}) + "\n" for doc in documents)


def main():
    with TemporaryDirectory() as name:
        root = Path(name)
        tokenizer = fixture(root / "weights")
        train = [f"0 1 {i}" for i in range(4)]
        held = [f"2 3 {i}" for i in range(4)]
        second = root / "2.jsonl.zst"
        with zstd.open(second, "wt", encoding="utf-8") as fp:
            fp.write(records([train[1], *held]))
        first = root / "1.jsonl"
        first.write_text(records(train))
        out = root / "packed"
        prepare(root, root / "weights", out, steps=1, batch=2, length=8)
        check_file(out / "train.bin", tokenizer, train)
        check_file(out / "validation.bin", tokenizer, held)
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["validation"]["duplicate_docs_excluded"] == 1

        # Distinct documents can share an entire aligned row.
        first.write_text(records(["0 1 2 3 4 5 6 7 8", "0 1 2 3 4 5 6 7 9"]))
        try:
            prepare(root, root / "weights", root / "bad", steps=1, batch=1, length=8)
        except ValueError as error:
            if "identical aligned" not in str(error):
                raise
        else:
            raise AssertionError("identical rows accepted")
        assert not (root / "bad").exists()


if __name__ == "__main__":
    main()
