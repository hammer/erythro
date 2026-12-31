"""Verify pure-Blood Parquet reader parity against Apache PyArrow across codecs, encodings, nulls, and filtering."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
RILL = ROOT / "rill" / "run"


def write_wordlevel_tokenizer(path: Path):
    vocab = {f"w{i}": i for i in range(1, 500)}
    vocab["<unk>"] = 0
    vocab["<eos>"] = 500
    tok = {
        "version": "1.0",
        "added_tokens": [{"id": 500, "content": "<eos>", "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    path.write_text(json.dumps(tok))
    return vocab


def expected_tokens(vocab, docs):
    toks, splits = [], []
    for d in docs:
        toks.extend(vocab.get(w, 0) for w in d.split())
        toks.append(500)
        splits.append(len(toks))
    return np.asarray(toks, dtype="<u4"), np.asarray(splits, dtype="<u8")


def make_table(rows):
    return pa.table({
        "unused_id": pa.array([i for i in range(len(rows))], type=pa.int64()),
        "text": pa.array([r[0] for r in rows], type=pa.string()),
        "score": pa.array([r[1] for r in rows], type=pa.float64()),
        "lang": pa.array([r[2] for r in rows], type=pa.string()),
        "unused_extra": pa.array([f"meta-{i}" for i in range(len(rows))], type=pa.string()),
    })


def verify_case(work: Path, name: str, tok_path: Path, vocab, **pq_kwargs):
    pq_path = work / f"{name}.parquet"
    # Row group 0: low scores (pruned by min_score=0.5)
    rg0 = [
        ("w1 w2 w3 w4", 0.1, "en"),
        ("w5 w6 w7 w8", 0.2, "en"),
        ("w9 w10 w11 w12", 0.3, "fr"),
    ]
    # Row group 1: mixed scores, nulls, and repeated strings (good for dictionary encoding)
    rg1 = [
        ("w101 w102 w103 w104", 0.9, "en"),
        (None, 0.95, "en"),
        ("w105 w106 w107 w108", None, "en"),
        ("w109 w110 w111 w112", 0.4, "en"),
        ("w113 w114 w115 w116", 0.85, "en"),
        ("w117 w118 w119 w120", 0.75, "en"),
    ]
    # Row group 2: validation docs
    rg2 = [
        ("w201 w202 w203 w204", 0.9, "en"),
        ("w205 w206 w207 w208", 0.8, "en"),
        ("w209 w210 w211 w212", 0.95, "en"),
    ]
    schema = make_table(rg0).schema
    with pq.ParquetWriter(pq_path, schema, **pq_kwargs) as writer:
        writer.write_table(make_table(rg0))
        writer.write_table(make_table(rg1))
        writer.write_table(make_table(rg2))

    out_dir = work / f"out_{name}"
    res = json.loads(subprocess.check_output([
        str(RILL), "prepare",
        "--tokenizer", str(tok_path),
        "--data", str(pq_path),
        "--out", str(out_dir),
        "--steps", "1", "--batch", "2", "--length", "6",
        "--filter-field", "score", "--min-score", "0.5",
    ], text=True))

    # Expected passing docs in order:
    # Train needs 1*2*6 + 1 = 13 tokens -> 3 docs * 5 tokens = 15 tokens (rg1[0], rg1[4], rg1[5])
    # Validation needs 2*6 + 1 = 13 tokens -> 3 docs * 5 tokens = 15 tokens (rg2[0], rg2[1], rg2[2])
    exp_train_toks, exp_train_splits = expected_tokens(vocab, [rg1[0][0], rg1[4][0], rg1[5][0]])
    exp_val_toks, exp_val_splits = expected_tokens(vocab, [rg2[0][0], rg2[1][0], rg2[2][0]])

    for fname, et, es in [("train.bin", exp_train_toks, exp_train_splits), ("validation.bin", exp_val_toks, exp_val_splits)]:
        with (out_dir / fname).open("rb") as fp:
            got_t = np.load(fp, allow_pickle=False)
            got_s = np.load(fp, allow_pickle=False)
            assert not fp.read(1)
        np.testing.assert_array_equal(got_t, et, strict=True)
        np.testing.assert_array_equal(got_s, es, strict=True)

    # Also check string equality filter (`lang == "fr"` matches only rg0[2]!).
    # Wait: test string filter on a small file with 4 "fr" docs so both train and val fill.
    assert res["train"]["documents"] == 3
    assert res["validation"]["documents"] == 3


def main():
    with TemporaryDirectory() as td:
        work = Path(td)
        tok_path = work / "tokenizer.json"
        vocab = write_wordlevel_tokenizer(tok_path)

        cases = [
            ("v1_uncompressed_plain", dict(compression="none", data_page_version="1.0", use_dictionary=False)),
            ("v1_snappy_dict", dict(compression="snappy", data_page_version="1.0", use_dictionary=True)),
            ("v1_gzip_dict", dict(compression="gzip", data_page_version="1.0", use_dictionary=True)),
            ("v1_zstd_dict", dict(compression="zstd", data_page_version="1.0", use_dictionary=True)),
            ("v1_lz4raw_plain", dict(compression="lz4", data_page_version="1.0", use_dictionary=False)),
            ("v2_zstd_dict", dict(compression="zstd", data_page_version="2.0", use_dictionary=True)),
            ("v2_snappy_delta_len", dict(compression="snappy", data_page_version="2.0", use_dictionary=False, column_encoding={"text": "DELTA_LENGTH_BYTE_ARRAY"})),
        ]
        for name, kwargs in cases:
            verify_case(work, name, tok_path, vocab, **kwargs)
            print(f"  [PASS] {name}")

        # Verify string equality filter + row-group pruning (`filter_eq`).
        eq_pq = work / "lang_filter.parquet"
        rg_de = [(f"w{i} w{i+1} w{i+2}", 1.0, "de") for i in range(1, 20, 3)]
        rg_en = [(f"w{i} w{i+1} w{i+2}", 1.0, "en") for i in range(30, 54, 3)]
        with pq.ParquetWriter(eq_pq, make_table(rg_de).schema, compression="zstd", data_page_version="2.0") as w:
            w.write_table(make_table(rg_de))
            w.write_table(make_table(rg_en))
        eq_out = work / "out_eq"
        eq_res = json.loads(subprocess.check_output([
            str(RILL), "prepare",
            "--tokenizer", str(tok_path), "--data", str(eq_pq), "--out", str(eq_out),
            "--steps", "1", "--batch", "1", "--length", "6",
            "--filter-field", "lang", "--filter-eq", "en",
        ], text=True))
        with (eq_out / "train.bin").open("rb") as fp:
            got_t = np.load(fp, allow_pickle=False)
        exp_t, _ = expected_tokens(vocab, [rg_en[0][0], rg_en[1][0]])
        np.testing.assert_array_equal(got_t, exp_t, strict=True)
        print("  [PASS] string_filter_eq_with_rg_pruning")

    print("All PyArrow Parquet parity checks PASSED!")


if __name__ == "__main__":
    main()
