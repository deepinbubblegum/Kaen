"""Train Kaen's byte-level BPE tokenizer (Thai / English / Python) and optionally encode a corpus.

Usage:
    python scripts/train_tokenizer.py --files data/raw/*.txt --out tokenizer/
    python scripts/train_tokenizer.py --load tokenizer/ --encode data/raw/*.txt --encode-out data/train.bin
"""
from __future__ import annotations

import argparse
import glob
import os
import unicodedata
from array import array
from typing import Iterable, Iterator

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

VOCAB_SIZE = 32768
SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
    "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<think>", "</think>",
]

# Oniguruma regex (Ruby semantics: ^ matches at every line start). Alternatives are tried in order.
PRETOKENIZE_PATTERN = "|".join([
    r"^[ \t]+",                                # leading indentation
    r"(?:\r?\n)+",                             # newlines
    r" ?[\u0E00-\u0E7F]+",                     # Thai runs (whole Thai block, incl. Thai digits)
    r"\p{N}",                                  # single digits
    r" ?[[\p{L}\p{M}]&&[^\u0E00-\u0E7F]]+",    # non-Thai words (English, identifiers)
    r" ?[^\s\p{L}\p{M}\p{N}]+",                # punctuation / code operators
    r"[ \t]+(?![^ \t\r\n])",                   # whitespace run, leaving one space for the next word
    r"\s+",
])

SAMPLES = {
    "thai": "ภาษาไทยเป็นภาษาที่มีเอกลักษณ์ ไม่มีการเว้นวรรคระหว่างคำ ราคา ๑๒๓ บาท หรือ 456 บาท",
    "english": "The quick brown fox jumps over the lazy dog. It's 2026, and models read 3.14159 digits.",
    "python": "def fib(n: int) -> int:\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\n\nprint([fib(i) for i in range(10)])  # 0..9\n",
    "chat": "<|system|>You are Kaen.<|end|><|user|>สวัสดีครับ ช่วยเขียน for-loop ให้หน่อย<|end|><|assistant|><think>ผู้ใช้ต้องการ loop</think>for i in range(3):\n    print(i)<|end|>",
}


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def iter_files(files: list[str]) -> Iterator[str]:
    for path in files:
        yield from iter_line_chunks(path)


def train(texts: Iterable[str], vocab_size: int = VOCAB_SIZE, min_frequency: int = 2) -> PreTrainedTokenizerFast:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    # Special-token strings (e.g. the "<|eos|>" doc separator) must not be learned as BPE merges.
    tok.train_from_iterator((strip_special(t) for t in texts), trainer=trainer)
    return wrap(tok)


def strip_special(text: str) -> str:
    for special in SPECIAL_TOKENS:
        text = text.replace(special, " ")
    return text


def wrap(tok: Tokenizer) -> PreTrainedTokenizerFast:
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<|pad|>", bos_token="<|bos|>", eos_token="<|eos|>", unk_token="<|unk|>",
        additional_special_tokens=SPECIAL_TOKENS[4:],
        clean_up_tokenization_spaces=False,
    )
    assert fast.pad_token_id == 0, "pad must be id 0 (Stage 1 ignore_index)"
    return fast


def sanity_check(tokenizer: PreTrainedTokenizerFast, samples: dict[str, str] = SAMPLES) -> dict[str, float]:
    """Assert lossless round-trip on every sample; return chars/token per sample."""
    ratios = {}
    for name, text in samples.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        expected = unicodedata.normalize("NFC", text)
        assert decoded == expected, f"round-trip failed for {name!r}:\n{expected!r}\n!=\n{decoded!r}"
        ratios[name] = len(text) / max(len(ids), 1)
        print(f"  {name:8s} {len(text):5d} chars  {len(ids):5d} tokens  {ratios[name]:.2f} chars/token")
    for special in SPECIAL_TOKENS:
        assert len(tokenizer.encode(special, add_special_tokens=False)) == 1, f"{special} not atomic"
    return ratios


def iter_line_chunks(path: str, chunk_chars: int = 1 << 20) -> Iterator[str]:
    """Yield ~chunk_chars pieces of a file, split only at line ends, so RAM stays bounded."""
    buf, size = [], 0
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            buf.append(line)
            size += len(line)
            if size >= chunk_chars:
                yield "".join(buf)
                buf, size = [], 0
    if buf:
        yield "".join(buf)


def encode_to_bin(tokenizer: PreTrainedTokenizerFast, files: list[str], out_path: str,
                  chunk_chars: int = 1 << 20, batch_chunks: int = 16) -> int:
    """Stream files into a flat uint16 token stream, one <|eos|> after each file.

    Files are read in line-aligned chunks and encoded in parallel batches; peak RAM is about
    chunk_chars * batch_chunks characters regardless of file size.
    """
    assert len(tokenizer) <= 1 << 16, "vocab does not fit uint16"
    eos = tokenizer.eos_token_id
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    total = 0

    def flush(batch: list[str], out) -> int:
        n = 0
        for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]:
            array("H", ids).tofile(out)  # native byte order (little-endian on x86/ARM)
            n += len(ids)
        return n

    with open(out_path, "wb") as out:
        for path in files:
            batch = []
            for chunk in iter_line_chunks(path, chunk_chars):
                batch.append(chunk)
                if len(batch) == batch_chunks:
                    total += flush(batch, out)
                    batch = []
            if batch:
                total += flush(batch, out)
            array("H", [eos]).tofile(out)
            total += 1
            print(f"  encoded {path} ({total:,} tokens so far)")
    print(f"wrote {total:,} tokens to {out_path}")
    return total


def expand(patterns: list[str]) -> list[str]:
    files = sorted({p for pat in patterns for p in glob.glob(pat, recursive=True)})
    if not files:
        raise SystemExit(f"no files matched {patterns}")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", help="training text files (globs ok)")
    ap.add_argument("--out", default="tokenizer", help="output directory")
    ap.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--load", help="load an existing tokenizer dir instead of training")
    ap.add_argument("--encode", nargs="+", help="files to encode into a uint16 .bin stream")
    ap.add_argument("--encode-out", default="data/train.bin")
    args = ap.parse_args()

    if args.load:
        tokenizer = PreTrainedTokenizerFast.from_pretrained(args.load)
    else:
        if not args.files:
            ap.error("--files is required unless --load is given")
        tokenizer = train(iter_files(expand(args.files)), args.vocab_size, args.min_frequency)
        tokenizer.save_pretrained(args.out)
        print(f"saved tokenizer ({len(tokenizer)} tokens) to {args.out}")

    print("sanity check:")
    sanity_check(tokenizer)
    if args.encode:
        encode_to_bin(tokenizer, expand(args.encode), args.encode_out)


if __name__ == "__main__":
    main()
