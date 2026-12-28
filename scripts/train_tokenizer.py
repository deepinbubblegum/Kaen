"""Train Kaen's byte-level BPE tokenizer (Thai / English / Python) and optionally encode a corpus. unigram_from() turns
a trained BPE into a Unigram model over the same vocabulary (Viterbi encoding); unigram_pruned() makes a Unicode
Unigram (whole characters, byte fallback) by pruning a bigger BPE's vocabulary down, as SentencePiece does.

Usage:
    python scripts/train_tokenizer.py --files data/raw/*.txt --out tokenizer/
    python scripts/train_tokenizer.py --files data/raw/*.txt --out c1/ --pattern c1 --max-space-run 16
    python scripts/train_tokenizer.py --load tokenizer/ --encode data/raw/*.txt --encode-out data/train.bin

--pattern: a name in PATTERNS (v1 = tokenizer/tokenizer.json's) or an Oniguruma regex of your own.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import unicodedata
from array import array
from collections import Counter
from typing import Iterable, Iterator

import numpy as np
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from inspect_tokenizer import byte_decoder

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
_THAI_RUN = r" ?[\u0E00-\u0E7F]+"
_C1 = PRETOKENIZE_PATTERN.replace(_THAI_RUN, r" ?[\u0E00-\u0E4F\u0E5A-\u0E7F]+")  # Thai digits ๐-๙ go to \p{N}
PATTERNS = {
    "v1": PRETOKENIZE_PATTERN,
    "c1": _C1,                                        # Thai digits one per token, like 0-9
    "c2": _C1.replace(r"|\p{N}|", r"| ?\p{N}|"),       # + a space before a digit joins the digit
}
assert len(set(PATTERNS.values())) == 3, "a PATTERNS replace missed"
WORD_SEP = "\x1f"  # train(word_sep=...): marks the word boundaries no merge may cross (stripped after training)

SAMPLES = {
    "thai": "ภาษาไทยเป็นภาษาที่มีเอกลักษณ์ ไม่มีการเว้นวรรคระหว่างคำ ราคา ๑๒๓ บาท หรือ 456 บาท",
    "english": "The quick brown fox jumps over the lazy dog. It's 2026, and models read 3.14159 digits.",
    "python": "def fib(n: int) -> int:\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\n\nprint([fib(i) for i in range(10)])  # 0..9\n",
    "chat": "<|system|>You are Kaen.<|end|><|user|>สวัสดีครับ ช่วยเขียน for-loop ให้หน่อย<|end|><|assistant|><think>ผู้ใช้ต้องการ loop</think>for i in range(3):\n    print(i)<|end|>",
}


def pre_tokenizer(pattern: str = PRETOKENIZE_PATTERN, max_space_run: int | None = None,
                  word_sep: str | None = None, byte_level: bool = True) -> pre_tokenizers.PreTokenizer:
    """Split by pattern, cut runs of spaces / tabs into pieces of at most max_space_run (so no whitespace token is
    longer), then bytes (byte_level). word_sep (training only): split at it first and drop it, so no merge crosses
    it."""
    steps = [pre_tokenizers.Split(word_sep, behavior="removed")] if word_sep else []
    steps.append(pre_tokenizers.Split(Regex(PATTERNS.get(pattern, pattern)), behavior="isolated"))
    if max_space_run:
        steps.append(pre_tokenizers.Split(Regex(f"[ \\t]{{{max_space_run}}}"), behavior="isolated"))
    if byte_level:
        steps.append(pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False))
    return pre_tokenizers.Sequence(steps)


def build_tokenizer(pattern: str = PRETOKENIZE_PATTERN, max_space_run: int | None = None,
                    word_sep: str | None = None) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token=None, byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizer(pattern, max_space_run, word_sep)
    tok.decoder = decoders.ByteLevel()
    return tok


def iter_files(files: list[str]) -> Iterator[str]:
    for path in files:
        yield from iter_line_chunks(path)


def train(texts: Iterable[str], vocab_size: int = VOCAB_SIZE, min_frequency: int = 2,
          pattern: str = PRETOKENIZE_PATTERN, max_space_run: int | None = None, word_sep: str | None = None,
          show_progress: bool = True) -> Tokenizer:
    """BPE on texts. word_sep: the texts mark word boundaries with it; merges never cross them, and the tokenizer
    returned encodes plain text (its pre-tokenizer without word_sep), so encoding needs no word segmenter."""
    tok = build_tokenizer(pattern, max_space_run, word_sep)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=show_progress,
    )
    # Special-token strings (e.g. the "<|eos|>" doc separator) must not be learned as BPE merges.
    tok.train_from_iterator((strip_special(t) for t in texts), trainer=trainer)
    assert tok.token_to_id("<|pad|>") == 0, "pad must be id 0"
    if word_sep:
        tok.pre_tokenizer = pre_tokenizer(pattern, max_space_run)
        probe = f"ก{word_sep}ข"
        assert tok.decode(tok.encode(probe).ids) == probe, "word_sep still in the pre-tokenizer"
    return tok


def unigram_from(bpe: Tokenizer, texts: list[str], pattern: str = PRETOKENIZE_PATTERN,
                 max_space_run: int | None = None, word_sep: str | None = None) -> Tokenizer:
    """bpe's vocabulary, ids unchanged, as a Unigram model: encoding picks the most likely segmentation of each
    pre-token (Viterbi) instead of applying merges by rank, which can join the end of one word to the next. A token's
    score is the log of its share of the tokens bpe makes of texts, split at word_sep as in training (+0.5 each, so
    every token stays usable). Normalizer, pre-tokenizer, decoder and special tokens stay bpe's."""
    counter = Tokenizer.from_str(bpe.to_str())
    counter.pre_tokenizer = pre_tokenizer(pattern, max_space_run, word_sep)
    n = id_counts(counter, texts)
    raw = json.loads(bpe.to_str())
    vocab = raw["model"]["vocab"]
    pieces = sorted(vocab, key=vocab.get)
    assert [vocab[p] for p in pieces] == list(range(len(n))), "BPE ids are not 0..V-1"
    assert set(pre_tokenizers.ByteLevel.alphabet()) <= set(pieces), "a byte has no token: encoding could fail"
    raw["model"] = {"type": "Unigram", "unk_id": None, "byte_fallback": False,
                    "vocab": [[p, float(x)] for p, x in zip(pieces, log_shares(n))]}
    return Tokenizer.from_str(json.dumps(raw))


def id_counts(tok: Tokenizer, texts: list[str]) -> np.ndarray:
    """How many times tok makes each id on texts (special-token strings blanked out first)."""
    n = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for i in range(0, len(texts), 4096):
        encs = tok.encode_batch_fast([strip_special(t) for t in texts[i : i + 4096]], add_special_tokens=False)
        n += np.bincount(np.concatenate([np.array(e.ids, dtype=np.int64) for e in encs]), minlength=len(n))
    return n


def log_shares(n: np.ndarray) -> np.ndarray:
    """Unigram scores from counts: the log of each share, +0.5 each so that no piece is unusable."""
    return np.log((n + 0.5) / (n.sum() + 0.5 * len(n)))


BYTE_PIECES = [f"<0x{b:02X}>" for b in range(256)]  # byte fallback: ids 10-265 of a unicode_unigram()
HIGH_BYTES = BYTE_PIECES[128:]  # without <0x00>-<0x7F>: unused when every ASCII character is a piece


def unicode_unigram(pieces: list[str], scores, pattern: str = PRETOKENIZE_PATTERN, max_space_run: int | None = None,
                    word_sep: str | None = None, byte_pieces: list[str] = BYTE_PIECES) -> Tokenizer:
    """A Unigram over whole characters: ids = SPECIAL_TOKENS, byte_pieces (a character no piece covers is encoded as
    its UTF-8 bytes, so nothing is ever <|unk|>), then pieces with their scores. The pre-tokenizer splits as
    pre_tokenizer() without ByteLevel, so a Thai character is one lattice step, not three. Byte pieces score -1e9:
    the model also matches them against the text, and literal "<0x41>" must stay 6 characters, not become "A".
    byte_pieces = HIGH_BYTES: every ASCII character must then be a piece of its own."""
    vocab = [(t, -1e9) for t in (*SPECIAL_TOKENS, *byte_pieces)] + list(zip(pieces, map(float, scores)))
    assert len({p for p, _ in vocab}) == len(vocab), "a piece is a special token, a byte piece or twice in pieces"
    no_byte = {chr(int(b[3:5], 16)) for b in set(BYTE_PIECES) - set(byte_pieces)}
    assert all(int(b[3:5], 16) < 0x80 for b in set(BYTE_PIECES) - set(byte_pieces)) and no_byte <= set(pieces), \
        f"no byte piece and no piece for {sorted(no_byte - set(pieces))[:5]}: they would be <|unk|>"
    tok = Tokenizer(models.Unigram(vocab, SPECIAL_TOKENS.index("<|unk|>"), byte_fallback=True))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizer(pattern, max_space_run, word_sep, byte_level=False)
    tok.decoder = decoders.Sequence([decoders.ByteFallback(), decoders.Fuse()])
    tok.add_special_tokens(SPECIAL_TOKENS)
    return tok


def split_score(piece: str, logp: dict[str, float], longest: int) -> float:
    """The best score of piece cut into two or more other pieces of logp (-inf if it cannot be)."""
    best = [0.0] + [-math.inf] * len(piece)
    for b in range(1, len(piece) + 1):
        for a in range(max(0, b - longest), b):
            x = logp.get(piece[a:b]) if b - a < len(piece) else None
            if x is not None and best[a] + x > best[b]:
                best[b] = best[a] + x
    return best[-1]


def char_counts(texts: list[str], skip: str = "") -> Counter:
    """How many times each character occurs in texts (those in skip left out)."""
    c = Counter()
    for t in texts:
        c.update(t)
    for ch in skip:
        c.pop(ch, None)
    return c


def unigram_pruned(bpe: Tokenizer, texts: list[str], vocab_size: int, pattern: str = PRETOKENIZE_PATTERN,
                   max_space_run: int | None = None, word_sep: str | None = None, shrink: float = 0.25,
                   log=print, byte_pieces: list[str] = BYTE_PIECES, add_pieces=(), protect: tuple[str, ...] = ()
                   ) -> Tokenizer:
    """A unicode_unigram() of vocab_size ids, pruned from bpe's tokens that are whole characters (a bigger BPE than
    vocab_size, trained on texts). Each round: Viterbi-encode texts (split at word_sep, as bpe was trained), score
    every piece by its share of the tokens, and drop the pieces whose loss is smallest, at most shrink of them a
    round, as SentencePiece prunes: loss = count x (its score - the best score of the same text cut into other
    pieces), how much likelihood the texts lose without it. bpe's single characters and protect are never dropped.
    A last round scores the pieces kept.
    - add_pieces: pieces bpe has no token for that join and compete like the rest (rare characters: one token, not
      one per UTF-8 byte, a character's split being its bytes at the lowest score of any piece; Thai clusters).
    - byte_pieces: see unicode_unigram (HIGH_BYTES: no ASCII byte pieces; bpe has every ASCII character)."""
    dec, vocab = byte_decoder(), json.loads(bpe.to_str())["model"]["vocab"]
    pieces = []
    for p, _ in sorted(vocab.items(), key=lambda kv: kv[1])[len(SPECIAL_TOKENS):]:
        try:
            pieces.append(bytes(dec[c] for c in p).decode("utf-8"))
        except UnicodeDecodeError:  # part of a character: byte fallback covers it
            pass
    fixed, have = {p for p in pieces if len(p) == 1} | set(protect), set(pieces)
    new = [p for p in dict.fromkeys(add_pieces) if p not in have]
    if new:
        log(f"  {len(new):,} pieces join, e.g. {' '.join(new[:12])}")
    pieces += new + [p for p in protect if p not in have and p not in new]
    head, scores = len(SPECIAL_TOKENS) + len(byte_pieces), np.zeros(len(pieces))  # round 0: fewest tokens wins
    while True:
        n = id_counts(unicode_unigram(pieces, scores, pattern, max_space_run, word_sep, byte_pieces), texts)[head:]
        scores = log_shares(n)
        drop = min(head + len(pieces) - vocab_size, max(1, int(shrink * len(pieces))))
        log(f"  {head + len(pieces):,} ids: {int((n == 0).sum()):,} pieces unused" +
            (f", dropping {drop:,}" if drop > 0 else ""))
        if drop <= 0:
            return unicode_unigram(pieces, scores, pattern, max_space_run, byte_pieces=byte_pieces)
        logp, longest, floor = dict(zip(pieces, scores)), max(map(len, pieces)), scores.min()
        loss = np.array([math.inf if p in fixed else 0.0 if c == 0 else
                         c * (x - (len(p.encode()) * floor if len(p) == 1 else split_score(p, logp, longest)))
                         for p, c, x in zip(pieces, n, scores)])
        assert np.isfinite(loss).sum() >= drop, "not enough pieces longer than one character to reach vocab_size"
        keep = np.sort(np.argsort(loss, kind="stable")[drop:])
        pieces, scores = [pieces[i] for i in keep], scores[keep]


def strip_special(text: str) -> str:
    for special in SPECIAL_TOKENS:
        text = text.replace(special, " ")
    return text


def sanity_check(tokenizer: Tokenizer, samples: dict[str, str] = SAMPLES) -> dict[str, float]:
    """Assert lossless round-trip on every sample; return chars/token per sample."""
    ratios = {}
    for name, text in samples.items():
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        expected = unicodedata.normalize("NFC", text)
        assert decoded == expected, f"round-trip failed for {name!r}:\n{expected!r}\n!=\n{decoded!r}"
        ratios[name] = len(text) / max(len(ids), 1)
        print(f"  {name:8s} {len(text):5d} chars  {len(ids):5d} tokens  {ratios[name]:.2f} chars/token")
    for special in SPECIAL_TOKENS:
        assert len(tokenizer.encode(special, add_special_tokens=False).ids) == 1, f"{special} not atomic"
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


def encode_to_bin(tokenizer: Tokenizer, files: list[str], out_path: str,
                  chunk_chars: int = 1 << 20, batch_chunks: int = 16) -> int:
    """Stream files into a flat uint16 token stream, one <|eos|> after each file.

    Files are read in line-aligned chunks and encoded in parallel batches; peak RAM is about
    chunk_chars * batch_chunks characters regardless of file size.
    """
    assert tokenizer.get_vocab_size() <= 1 << 16, "vocab does not fit uint16"
    eos = tokenizer.token_to_id("<|eos|>")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    total = 0

    def flush(batch: list[str], out) -> int:
        n = 0
        for enc in tokenizer.encode_batch_fast(batch, add_special_tokens=False):
            array("H", enc.ids).tofile(out)  # native byte order (little-endian on x86/ARM)
            n += len(enc.ids)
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
    ap.add_argument("--pattern", default="v1", help=f"pre-tokenizer regex: one of {list(PATTERNS)} or a regex")
    ap.add_argument("--max-space-run", type=int, help="cut space / tab runs into pieces of at most this many")
    ap.add_argument("--load", help="load an existing tokenizer dir instead of training")
    ap.add_argument("--encode", nargs="+", help="files to encode into a uint16 .bin stream")
    ap.add_argument("--encode-out", default="data/train.bin")
    args = ap.parse_args()

    if args.load:
        tokenizer = Tokenizer.from_file(os.path.join(args.load, "tokenizer.json"))
    else:
        if not args.files:
            ap.error("--files is required unless --load is given")
        tokenizer = train(iter_files(expand(args.files)), args.vocab_size, args.min_frequency, args.pattern,
                          args.max_space_run)
        os.makedirs(args.out, exist_ok=True)
        tokenizer.save(os.path.join(args.out, "tokenizer.json"))
        print(f"saved tokenizer ({tokenizer.get_vocab_size()} tokens) to {args.out}/tokenizer.json")

    print("sanity check:")
    sanity_check(tokenizer)
    if args.encode:
        encode_to_bin(tokenizer, expand(args.encode), args.encode_out)


if __name__ == "__main__":
    main()
