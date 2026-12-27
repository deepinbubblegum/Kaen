"""Inspect a byte-level BPE tokenizer.json before designing tokenizer_v2: its vocabulary by kind (Thai, Latin, digits,
whitespace, symbols, pieces of a UTF-8 character), and its cuts on Thai Wikipedia, Thai web, Python and numbers, with
the counts to improve on: Thai vowel / tone marks cut off their consonant, leading vowels (เ แ โ ใ ไ) cut off the
consonant after them, cuts inside a character, multi-digit tokens, indentation tokens.

    python scripts/inspect_tokenizer.py                                       # tokenizer/tokenizer.json, built-in text
    python scripts/inspect_tokenizer.py --sources /kaggle/input/kaen-data-v2  # + each val_v2.bin source's own text
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = {  # short texts of our own, one per kind the tokenizer must serve
    "thai_wiki": "กรุงเทพมหานครเป็นเมืองหลวงและนครที่มีประชากรมากที่สุดของประเทศไทย "
                 "ตั้งอยู่บนที่ราบลุ่มแม่น้ำเจ้าพระยา มีพื้นที่ประมาณ 1,568.7 ตารางกิโลเมตร",
    "thai_web": "วันนี้อากาศหนาวมากกก ใครจะออกไปเที่ยวอย่าลืมพกเสื้อกันหนาวไปด้วยนะคะ 555 "
                "โปรนี้เหลือแค่ 199.- บาทเท่านั้น!!",
    "english": "In 1969, Apollo 11 landed on the Moon; about 650 million people watched it live.",
    "python": "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n"
              "        if x is not None:\n            self.items.append(x)  # keep it\n"
              "        return len(self.items)\n",
    "numbers": "ปี 2567 (ค.ศ. 2024); 3.14159; 1,000,000 บาท; 12.5%; ๒๕๖๗; 0x1F",
}
MARKS = {chr(c) for c in (0x0E31, *range(0x0E34, 0x0E3B), *range(0x0E47, 0x0E4F))}  # sit on the consonant before
LEAD = set("เแโใไ")  # written before the consonant they belong to
SHOW = {" ": "␣", "\n": "↵", "\t": "→"}


def byte_decoder() -> dict[str, int]:
    """GPT-2's printable stand-in for each byte, inverted: a ByteLevel vocab string -> its bytes."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs = bs + [256 + i for i in range(256 - len(bs))]
    bs += [b for b in range(256) if b not in bs]
    return {chr(c): b for b, c in zip(bs, cs)}


def kind(b: bytes) -> str:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return "UTF-8 piece"
    t = s[1:] if s[:1] == " " and len(s) > 1 else s
    if s.isspace():
        return "whitespace"
    if all(0x0E00 <= ord(c) < 0x0E80 for c in t):
        return "thai"
    if t.isascii() and t.isalpha():
        return "latin"
    if t.isdigit():
        return "digits"
    if all(c.isalpha() or unicodedata.category(c).startswith("M") for c in t):
        return "other letters"
    if not any(c.isalnum() or c.isspace() for c in t):
        return "symbols"
    return "mixed"


def show(b: bytes) -> str:
    try:
        return "".join(SHOW.get(c, c) for c in b.decode("utf-8"))
    except UnicodeDecodeError:
        return f"<{b.hex()}>"


def cut_stats(pieces: list[bytes]) -> Counter:
    """Over the cuts between tokens: Thai cuts, and those that cut a mark off its consonant, a leading vowel off the
    consonant after it, or a character in two."""
    c, full, k = Counter(), b"".join(pieces), 0
    for p in pieces[:-1]:
        k += len(p)
        if 0x80 <= full[k] < 0xC0:  # a UTF-8 continuation byte: the cut is inside a character
            c["inside a character"] += 1
            continue
        j = k - 1
        while j > 0 and 0x80 <= full[j] < 0xC0:
            j -= 1
        left, right = full[j:k].decode("utf-8", "replace"), full[k:k + 4].decode("utf-8", "ignore")[:1]
        if right in MARKS:
            c["mark cut off"] += 1
        if left in LEAD:
            c["leading vowel cut off"] += 1
        c["thai cuts"] += 0x0E00 <= ord(left) < 0x0E80 and 0x0E00 <= ord(right or " ") < 0x0E80
    return c


def report(name: str, ids: list[int], pieces: list[bytes], show_tokens: int) -> dict:
    n, nbytes = len(ids), sum(map(len, pieces))
    chars = len(b"".join(pieces).decode("utf-8", "replace"))
    c, kinds = cut_stats(pieces), Counter(kind(p) for p in pieces)
    thai = c["thai cuts"] or 1
    print(f"\n[{name}] {n:,} tokens | {nbytes / n:.2f} B/tok, {chars / n:.2f} chars/tok | "
          f"Thai cuts {c['thai cuts']:,}: "
          f"mark cut off {c['mark cut off'] / thai:.1%}, leading vowel cut off {c['leading vowel cut off'] / thai:.1%} "
          f"| cuts inside a character {c['inside a character']:,}")
    print("  tokens: " + ", ".join(f"{k} {v / n:.0%}" for k, v in kinds.most_common()))
    print("  " + "\u2502".join(show(p) for p in pieces[:show_tokens]) + (" ..." if n > show_tokens else ""))  # │
    return {"tokens": n, "bytes_per_token": nbytes / n, "chars_per_token": chars / n, **c,
            "kinds": dict(kinds)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    ap.add_argument("--sources", help="a kaen-data-v2 directory: also each source's text from val_v2.bin")
    ap.add_argument("--stat-tokens", type=int, default=200_000, help="val_v2 tokens per source for the stats")
    ap.add_argument("--show", type=int, default=80, help="tokens to print per text")
    ap.add_argument("--json", help="write the numbers here")
    args = ap.parse_args(argv)

    tok, raw = Tokenizer.from_file(args.tokenizer), json.load(open(args.tokenizer, encoding="utf-8"))
    dec, special = byte_decoder(), {a["id"] for a in raw["added_tokens"]}
    vocab = {i: bytes(dec[ch] for ch in s) for s, i in raw["model"]["vocab"].items() if i not in special}
    print(f"{args.tokenizer}: {raw['model']['type']}, {len(vocab) + len(special):,} tokens ({len(special)} special), "
          f"normalizer {(raw.get('normalizer') or {}).get('type')}")
    print(f"pre-tokenizer split: {json.dumps(raw['pre_tokenizer'])[:400]}")
    kinds = Counter(kind(b) for b in vocab.values())
    print(f"\nvocabulary by kind ({len(vocab):,} regular tokens):")
    for k, v in kinds.most_common():
        ex = [show(b) for b in vocab.values() if kind(b) == k][:8]
        print(f"  {k:14} {v:7,} {v / len(vocab):6.1%}   e.g. {' '.join(ex)}")
    thai = [b.decode() for b in vocab.values() if kind(b) == "thai"]
    marks = [t for t in thai if t.lstrip(" ")[:1] in MARKS]
    leads = [t for t in thai if t[-1] in LEAD]
    digits = [t for t in (b.decode() for b in vocab.values() if kind(b) != "UTF-8 piece")
              if sum(c.isdigit() for c in t) > 1]
    spaces = sorted(len(b) for b in vocab.values() if b and set(b) == {32})
    lines = sorted(show(b) for b in vocab.values() if b and kind(b) == "whitespace" and set(b) != {32})
    print(f"Thai tokens starting with a vowel / tone mark: {len(marks):,} of {len(thai):,} "
          f"({len(marks) / len(thai):.1%}), e.g. {' '.join(marks[:10])}")
    print(f"Thai tokens ending with a leading vowel: {len(leads):,}, e.g. {' '.join(leads[:10])}")
    print(f"tokens with 2+ digits: {len(digits):,}, e.g. {' '.join(digits[:12])}")
    print(f"space-only tokens, by length: {spaces} | other whitespace: {' '.join(lines)}")
    out = {"vocab_kinds": dict(kinds), "thai": len(thai), "thai_mark_first": len(marks), "thai_lead_last": len(leads),
           "multi_digit": len(digits), "space_runs": spaces, "texts": {}}

    texts = {k: tok.encode(s).ids for k, s in SAMPLES.items()}
    if args.sources:
        m = json.load(open(os.path.join(args.sources, "manifest.json")))
        stream = np.fromfile(os.path.join(args.sources, "val_v2.bin"), dtype=np.uint16)
        sizes = [m["sources"][s]["val_tokens"] for s in m["train_order"]]
        for s, seg in zip(m["train_order"], np.split(stream, np.cumsum(sizes)[:-1])):
            texts[f"val_v2 {s}"] = seg[: args.stat_tokens].tolist()
    for name, ids in texts.items():
        ids = [i for i in ids if i in vocab]  # no special tokens (<|eos|> between documents)
        out["texts"][name] = report(name, ids, [vocab.get(i, b"") for i in ids], args.show)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Thai on a Windows console
    main()
