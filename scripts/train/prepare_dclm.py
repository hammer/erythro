"""Pack local DCLM documents in PithTrain 23db182 format for DeepSeek-V2-Lite.

Processes complete docs in deterministic file order. Uses the same tokenizer
special-token behavior and appends EOS explicitly. This does not reproduce
PithTrain's nondeterministic multiprocessing order or later GPU randperm.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
import zstandard as zstd
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def tokenizer(root):
    # PithTrain Worker.encode uses the tokenizer defaults, then appends EOS.
    if (root / "tokenizer_config.json").exists():
        tok = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
    else:
        backend = Tokenizer.from_file(str(root / "tokenizer.json"))
        bos, eos = backend.id_to_token(100000), backend.id_to_token(100001)
        if not bos or not eos or "end" not in eos.lower():
            raise ValueError("expected the DeepSeek-V2-Lite BOS/EOS vocabulary")
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend, bos_token=bos, eos_token=eos
        )
    tok.model_max_length = np.iinfo(np.uint64).max
    if not tok.is_fast or tok.eos_token_id != 100001 or tok.bos_token_id != 100000:
        raise ValueError("expected the DeepSeek-V2-Lite fast tokenizer")
    tok.backend_tokenizer.no_truncation()
    tok.backend_tokenizer.no_padding()
    return tok


def batches(paths):
    items = []
    chars = 0
    for path in paths:
        open_file = open if path.suffix == ".jsonl" else zstd.open
        with open_file(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                text = json.loads(line)["text"]
                items.append(text)
                chars += len(text)
                if len(items) >= 2048 or chars >= 4_000_000:
                    yield items
                    items, chars = [], 0
    if items:
        yield items


def packed(tok, paths):
    for items in batches(paths):
        encodings = tok.backend_tokenizer.encode_batch_fast(
            items, add_special_tokens=True
        )
        for i, enc in enumerate(encodings):
            ids = enc.ids
            if i < 2 and ids != tok.encode(items[i]):
                raise ValueError(
                    "fast batch tokenization diverged from PithTrain Worker.encode"
                )
            ids.append(tok.eos_token_id)
            yield np.asarray(ids, dtype="<u4")


def file_hash(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def pack(stream, path, required, *, exclude, accepted):
    """Stage complete documents on disk while computing the NPY header size."""
    start = time.monotonic()
    splits = []
    count = skipped = report = 0
    with TemporaryFile(dir=path.parent) as scratch:
        for doc in stream:
            key = hashlib.sha256(doc).digest()
            if key in exclude:
                skipped += 1
                continue
            if doc.max() >= 102400:
                raise ValueError("out-of-vocabulary token")
            accepted.add(key)
            count += len(doc)
            scratch.write(doc)
            splits.append(count)
            if count >= required:
                break
            if count >= report + 8_000_000:
                report = count
                print(
                    f"{path.name}: {count:,} / {required:,} tokens after {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        if count < required:
            raise ValueError(
                f"only {count} tokens available for {path.name}, need {required}"
            )
        with path.open("xb") as fp:
            header = {"descr": "<u4", "fortran_order": False, "shape": (count,)}
            np.lib.format.write_array_header_1_0(fp, header)
            scratch.seek(0)
            shutil.copyfileobj(scratch, fp)
            np.save(fp, np.asarray(splits, dtype="<u8"), allow_pickle=False)
    meta = {
        "tokens": count,
        "documents": len(splits),
        "duplicate_docs_excluded": skipped,
        "sha256": file_hash(path),
    }
    print(f"{path.name}: {meta}", flush=True)
    return meta


def rows(path, count, length):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    for i in range(0, count, length):
        yield hashlib.sha256(data[i : i + length]).digest()


def prepare(data, root, out, steps, batch, length):
    """Write training and validation streams with disjoint full documents and aligned rows."""
    if min(steps, batch, length) <= 0:
        raise ValueError("positive sizes required")
    if out.exists():
        raise FileExistsError(f"choose a fresh output directory: {out}")
    paths = sorted(
        p
        for p in data.rglob("*.jsonl*")
        if p.is_file()
        and p.name.endswith((".jsonl", ".jsonl.zst", ".jsonl.zstd"))
        and not any(x.startswith(".") for x in p.relative_to(data).parts)
    )
    if not paths:
        raise FileNotFoundError(f"no JSONL shards under {data}")
    tok = tokenizer(root)
    info = {
        "tokenizer_sha256": file_hash(root / "tokenizer.json"),
        "probe": tok.encode("Test") + [tok.eos_token_id],
        "source_files": [str(p.relative_to(data)) for p in paths],
        "steps": steps,
        "batch": batch,
        "length": length,
    }
    stream = packed(tok, paths)
    seen = set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as dirname:
        tmp = Path(dirname)
        train, held = tmp / "train.bin", tmp / "validation.bin"
        size = batch * length
        info["train"] = pack(
            stream, train, steps * size + 1, exclude=set(), accepted=seen
        )
        info["validation"] = pack(stream, held, size + 1, exclude=seen, accepted=set())
        shared = set(rows(held, size, length)).intersection(
            rows(train, steps * size, length)
        )
        if shared:
            raise ValueError(
                f"overlap: {len(shared)} identical aligned training rows in validation"
            )
        info["shared_rows"] = 0
        (tmp / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        tmp.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer",
        required=True,
        type=Path,
        help="local DeepSeek-V2-Lite tokenizer directory",
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="directory of JSONL or Zstandard JSONL shards",
    )
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--length", type=int, default=2048)
    args = parser.parse_args()
    os.environ.setdefault("RAYON_NUM_THREADS", str(min(32, os.cpu_count() or 1)))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    prepare(args.data, args.tokenizer, args.out, args.steps, args.batch, args.length)


if __name__ == "__main__":
    main()
