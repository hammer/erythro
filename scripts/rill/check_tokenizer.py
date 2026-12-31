"""Verify pure-Blood erythro_tokenizer parity against Hugging Face tokenizers."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

ROOT = Path(__file__).resolve().parents[2]
RILL = ROOT / "rill" / "run"

CORPUS = [
    "The quick brown fox jumps over the lazy dog. I'm don't they've WE'LL it's!",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\n",
    "Numbers: 0 1 42 1234567 9876543210. Leading   spaces\tand\n\nnewlines.",
    "Unicode: café naïve résumé — 中文测试 日本語 🚀🔥✨",
    "Repeated: " + "a" * 180 + " " + "ab" * 90,
]

SAMPLES = [
    "Hello, world! I'm testing don't THEY'VE we'll.",
    "   indented\n\n  code(1234567) + 42\r\n",
    "café naïve e\u0301 中文 🚀",
    "plain<|endoftext|>after",
    "a" * 150 + " " + "ab" * 80,
    "",
]


def run_blood(tok_path: Path, text: str, hf_default: bool = False, skip_special: bool = False):
    cmd = [str(RILL), "tokenize", str(tok_path), text]
    if hf_default:
        cmd.append("--hf-default")
    if skip_special:
        cmd.append("--skip-special")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def check_parity(name: str, tok: Tokenizer, work: Path, texts=SAMPLES, check_special=True):
    path = work / f"{name}.json"
    tok.save(str(path))
    for text in texts:
        # 1. Hugging Face default mode (recognizes special tokens + applies post-processor).
        hf_enc = tok.encode(text, add_special_tokens=True)
        bl = run_blood(path, text, hf_default=True, skip_special=False)
        assert bl["ids"] == hf_enc.ids, f"[{name} hf_default] text={text!r}\n  blood={bl['ids']}\n  hf   ={hf_enc.ids}"
        if text:
            hf_dec = tok.decode(hf_enc.ids, skip_special_tokens=True)
            bl_skip = run_blood(path, text, hf_default=True, skip_special=True)
            assert bl_skip["decoded"] == hf_dec, f"[{name} decode] text={text!r}\n  blood={bl_skip['decoded']!r}\n  hf   ={hf_dec!r}"

        # 2. Pretrain mode: no post-processor; special token strings stay literal when check_special=True.
        if check_special and "<|endoftext|>" not in text:
            hf_raw = tok.encode(text, add_special_tokens=False)
            bl_pre = run_blood(path, text, hf_default=False, skip_special=False)
            assert bl_pre["ids"] == hf_raw.ids, f"[{name} pretrain] text={text!r}\n  blood={bl_pre['ids']}\n  hf   ={hf_raw.ids}"


def build_gpt2(work: Path):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def build_llama3(work: Path):
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=pattern, behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|begin_of_text|>", "<|end_of_text|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def build_qwen3(work: Path):
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(pattern=pattern, behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|endoftext|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS, trainer=trainer)
    return tok


def build_metaspace(work: Path):
    tok = Tokenizer(models.BPE(byte_fallback=True, unk_token="<unk>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)
    tok.decoder = decoders.Sequence([
        decoders.ByteFallback(),
        decoders.Metaspace(replacement="▁", prepend_scheme="always"),
    ])
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    trainer = trainers.BpeTrainer(
        vocab_size=500,
        special_tokens=["<unk>", "<s>", "</s>", "<|endoftext|>", *byte_tokens],
    )
    tok.train_from_iterator(CORPUS[:3], trainer=trainer)
    # Mark byte tokens as non-special vocab entries just like Llama-2/Mistral SPM tokenizers.
    raw = json.loads(tok.to_str())
    raw["added_tokens"] = [t for t in raw["added_tokens"] if not t["content"].startswith("<0x")]
    return Tokenizer.from_str(json.dumps(raw))


def build_wordlevel(work: Path):
    vocab = {str(i): i for i in range(100)}
    vocab.update({"<begin>": 100, "<end>": 101})
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="<begin> $A",
        special_tokens=[("<begin>", 100)],
    )
    return tok


def main():
    with TemporaryDirectory() as td:
        work = Path(td)
        check_parity("gpt2", build_gpt2(work), work)
        check_parity("llama3", build_llama3(work), work)
        check_parity("qwen3", build_qwen3(work), work)
        check_parity("metaspace", build_metaspace(work), work, texts=[
            "Hello world! Testing byte fallback 🚀 café",
            "   leading spaces and 12345",
            "plain<|endoftext|>after",
        ])
        check_parity("wordlevel", build_wordlevel(work), work, texts=["0 1 2 42 999", "5 6 7"])
    print("All Hugging Face tokenizer parity checks PASSED (gpt2, llama3, qwen3, metaspace+byte_fallback, wordlevel)!")


if __name__ == "__main__":
    main()
