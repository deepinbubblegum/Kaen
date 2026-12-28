"""Inspect a tokenizer.json (byte-level BPE or Unigram, or a Unicode Unigram with byte fallback) for tokenizer_v2:
its vocabulary by kind (Thai, Latin, digits, whitespace, symbols, pieces of a UTF-8 character), and its cuts on Thai
Wikipedia, Thai web, Python and numbers, with the counts to improve on: Thai vowel / tone marks cut off their
consonant, leading vowels (เ แ โ ใ ไ) cut off the consonant after them, cuts inside a character, multi-digit tokens,
indentation tokens. With --newmm, also the Thai cuts that fall inside a word and the word starts kept as cuts,
against PyThaiNLP's newmm (pip install pythainlp).

    python scripts/inspect_tokenizer.py                                       # tokenizer/tokenizer.json, built-in text
    python scripts/inspect_tokenizer.py --sources /kaggle/input/kaen-data-v2  # + each val_v2.bin source's own text
    python scripts/inspect_tokenizer.py --sources DIR --newmm --compare A=tokenizer/tokenizer.json B=B/tokenizer.json

--compare encodes the same text with every tokenizer: val_v2.bin's ids are decoded with --tokenizer (the one the data
was encoded with), one document at a time. Per tokenizer and text, also: encode speed (encode_batch_fast, every
core), <unk> tokens, and the documents that do not decode back exactly; and the totals over all of val_v2. gate()
reads the result: does a candidate pass to replace another.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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
THAI_DIGITS = set("๐๑๒๓๔๕๖๗๘๙")
SHOW = {" ": "␣", "\n": "↵", "\t": "→"}
THAI_RUN = re.compile("[\u0E00-\u0E7F]+")  # the Thai block, as the pre-tokenizer's Thai runs
THAI_WORDS = re.compile("[\u0E00-\u0E4F\u0E5A-\u0E7F]+")  # Thai letters: the block without the digits ๐-๙
BYTE_PIECE = re.compile("<0x([0-9A-F]{2})>")  # byte fallback: the piece of one byte


def byte_decoder() -> dict[str, int]:
    """GPT-2's printable stand-in for each byte, inverted: a ByteLevel vocab string -> its bytes."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs = bs + [256 + i for i in range(256 - len(bs))]
    bs += [b for b in range(256) if b not in bs]
    return {chr(c): b for b, c in zip(bs, cs)}


def vocab_bytes(path: str) -> tuple[dict, dict, set]:
    """A tokenizer.json's raw json, {id: the bytes of text it stands for} of the regular tokens, and the special ids.
    A ByteLevel token is GPT-2's stand-ins for bytes; any other is its own text in UTF-8, except with byte fallback,
    where <0xXX> is the one byte XX."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    special, m = {a["id"] for a in raw["added_tokens"]}, raw["model"]
    v = m["vocab"]
    ids = v.items() if isinstance(v, dict) else ((s, i) for i, (s, _) in enumerate(v))  # BPE {s: id}, Unigram [[s, x]]
    if (raw.get("decoder") or {}).get("type") == "ByteLevel":
        dec = byte_decoder()
        return raw, {i: bytes(dec[ch] for ch in s) for s, i in ids if i not in special}, special
    fallback = m.get("byte_fallback")

    def piece(s: str) -> bytes:
        b = fallback and BYTE_PIECE.fullmatch(s)
        return bytes([int(b.group(1), 16)]) if b else s.encode()
    return raw, {i: piece(s) for s, i in ids if i not in special}, special


def token_lengths(path: str) -> list[int]:
    """Bytes of text per token id (special tokens: 0), for bits per byte."""
    _, vocab, special = vocab_bytes(path)
    out = [0] * (max(*vocab, *special) + 1)
    for i, b in vocab.items():
        out[i] = len(b)
    return out


def newmm():
    """PyThaiNLP's newmm word segmenter (safe mode: a very long run is cut into windows first, so no run hangs)."""
    from pythainlp.tokenize.newmm import segment
    return lambda run: segment(run, safe_mode=True)


def tcc():
    """PyThaiNLP's Thai Character Clusters, TCC+ (tcc_p: its plain tcc cuts เมื่อ as เมื|่|อ)."""
    from pythainlp.tokenize.tcc_p import segment
    return segment


def word_starts(text: str, segment) -> set[int]:
    """Char offsets inside the runs of Thai letters of text where segment(run) starts a new word (digits are left
    to the digit rules)."""
    out = set()
    for m in THAI_WORDS.finditer(text):
        words, k = segment(m.group()), m.start()
        assert "".join(words) == m.group(), (m.group(), words)
        for w in words[:-1]:
            k += len(w)
            out.add(k)
    return out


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
    """Printable: ␣ ↵ → for space / newline / tab, escapes for other control characters and line breaks (\\x0b,
    \\x1c, \\u2028 ... would break the log's lines), <hex> for a piece of a UTF-8 character."""
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return f"<{b.hex()}>"
    return "".join(SHOW.get(c) or (c if unicodedata.category(c) not in ("Cc", "Zl", "Zp") else
                                   f"\\x{ord(c):02x}" if ord(c) < 256 else f"\\u{ord(c):04x}") for c in s)


def cut_stats(pieces: list[bytes], starts: set[int] | None = None, tccs: set[int] | None = None) -> Counter:
    """Over the cuts between tokens: Thai cuts, and those that cut a mark off its consonant, a leading vowel off the
    consonant after it, or a character in two. With starts (word_starts of the text): of the cuts between two Thai
    letters, those inside a word, and the word starts that are cuts. With tccs (word_starts with tcc()): of the cuts
    between two Thai letters, those inside a Thai character cluster."""
    c, full, k, ch = Counter(), b"".join(pieces), 0, 0
    for p in pieces[:-1]:
        k += len(p)
        ch += sum(not 0x80 <= x < 0xC0 for x in p)  # characters begun so far = the char offset of a clean cut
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
        thai = 0x0E00 <= ord(left) < 0x0E80 and 0x0E00 <= ord(right or " ") < 0x0E80
        c["thai cuts"] += thai
        if thai and (starts is not None or tccs is not None) and not {left, right} & THAI_DIGITS:  # two letters
            c["thai letter cuts"] += 1
            if starts is not None:
                c["word start kept" if ch in starts else "cut inside a word"] += 1
            if tccs is not None:
                c["cut inside a TCC"] += ch not in tccs
    if starts is not None:
        c["word starts"] += len(starts)
    return c




def vocab_report(name: str, path: str) -> dict:
    """Print a tokenizer's vocabulary by kind and the Thai / digit / whitespace token counts; return them."""
    raw, vocab, special = vocab_bytes(path)
    print(f"\n==== {name}: {path}: {raw['model']['type']}, {len(vocab) + len(special):,} tokens ({len(special)} "
          f"special), normalizer {(raw.get('normalizer') or {}).get('type')}")
    print(f"pre-tokenizer: {json.dumps(raw['pre_tokenizer'])[:600]}")
    kinds = Counter(kind(b) for b in vocab.values())
    print(f"vocabulary by kind ({len(vocab):,} regular tokens):")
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
          f"({len(marks) / max(len(thai), 1):.1%}), e.g. {' '.join(marks[:10])}")
    print(f"Thai tokens ending with a leading vowel: {len(leads):,}, e.g. {' '.join(leads[:10])}")
    print(f"tokens with 2+ digits: {len(digits):,}, e.g. {' '.join(digits[:12])}")
    print(f"space-only tokens, by length: {spaces} | other whitespace: {' '.join(lines)}")
    return {"vocab_kinds": dict(kinds), "thai": len(thai), "thai_mark_first": len(marks), "thai_lead_last": len(leads),
            "multi_digit": len(digits), "space_runs": spaces}


def text_stats(docs: list[list[bytes]], starts: list[set] | None, tccs: list[set] | None = None) -> dict:
    """Tokens, B/tok, chars/tok, cut_stats summed over the documents (no cut between two documents), token kinds."""
    c, kinds = Counter(), Counter()
    for pieces, st, tc in zip(docs, starts or [None] * len(docs), tccs or [None] * len(docs)):
        c.update(cut_stats(pieces, st, tc))
        kinds.update(kind(p) for p in pieces)
    n = sum(map(len, docs)) or 1
    nbytes = sum(len(p) for d in docs for p in d)
    chars = sum(len(b"".join(d).decode("utf-8", "replace")) for d in docs)
    return {"tokens": n, "bytes_per_token": nbytes / n, "chars_per_token": chars / n, **c, "kinds": dict(kinds)}


def row(name: str, r: dict, words: bool) -> str:
    thai = r.get("thai cuts", 0) or 1
    letters = r.get("thai letter cuts", 0) or 1
    w = (f", inside a word {r.get('cut inside a word', 0) / letters:.1%}, inside a TCC "
         f"{r.get('cut inside a TCC', 0) / letters:.1%} | word starts kept "
         f"{r.get('word start kept', 0) / max(r.get('word starts', 0), 1):.1%}") if words else ""
    return (f"  {name:>9} {r['tokens']:9,} tok {r['bytes_per_token']:6.2f} B/tok {r['chars_per_token']:5.2f} ch/tok | "
            f"Thai cuts {r.get('thai cuts', 0):,}: mark off {r.get('mark cut off', 0) / thai:.1%}, "
            f"lead off {r.get('leading vowel cut off', 0) / thai:.1%}{w} | "
            f"inside a char {r.get('inside a character', 0):,} | unk {r['unk']:,}, not round-trip {r['bad_docs']:,} | "
            f"{r['mb_per_s']:.1f} MB/s\n"
            f"  {'':9} kinds: " + ", ".join(f"{k} {v / r['tokens']:.0%}" for k, v in
                                             sorted(r["kinds"].items(), key=lambda kv: -kv[1])))


def source_docs(data_dir: str, tok: Tokenizer, stat_tokens: int) -> dict[str, list[str]]:
    """{"val_v2 <source>": whole documents from the start of each source of val_v2.bin, at least stat_tokens tokens
    (0: all)}: cut at <|eos|>, decoded with tok (the data's tokenizer) and stripped, as prepare_data wrote them."""
    m = json.load(open(os.path.join(data_dir, "manifest.json")))
    stream, eos = np.fromfile(os.path.join(data_dir, "val_v2.bin"), dtype=np.uint16), tok.token_to_id("<|eos|>")
    sizes, out = [m["sources"][s]["val_tokens"] for s in m["train_order"]], {}
    for s, seg in zip(m["train_order"], np.split(stream, np.cumsum(sizes)[:-1])):
        bounds, ids, n = [-1, *np.flatnonzero(seg == eos).tolist(), len(seg)], [], 0
        for a, b in zip(bounds, bounds[1:]):
            if stat_tokens and n >= stat_tokens:
                break
            ids.append(seg[a + 1 : b].tolist())
            n += b - a
        out[f"val_v2 {s}"] = [d for d in (t.strip() for t in tok.decode_batch(ids, skip_special_tokens=False)) if d]
    return out


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"),
                    help="the tokenizer to inspect, and the one val_v2.bin was encoded with (decodes it)")
    ap.add_argument("--compare", nargs="+", metavar="NAME=PATH", help="inspect these tokenizers side by side instead")
    ap.add_argument("--sources", help="a kaen-data-v2 directory: also each source's text from val_v2.bin")
    ap.add_argument("--stat-tokens", type=int, default=0, help="val_v2 tokens per source for the stats (0: all)")
    ap.add_argument("--newmm", action="store_true",
                    help="count Thai cuts inside a newmm word and inside a TCC+ cluster (pip install pythainlp)")
    ap.add_argument("--show", type=int, default=80, help="tokens to print per text and tokenizer")
    ap.add_argument("--json", help="write the numbers here")
    args = ap.parse_args(argv)

    paths = (dict(x.split("=", 1) for x in args.compare) if args.compare else
             {os.path.basename(os.path.dirname(os.path.abspath(args.tokenizer))) or "tokenizer": args.tokenizer})
    out = {"texts": {}, "tokenizers": {n: {"path": p, **vocab_report(n, p), "texts": {}} for n, p in paths.items()}}
    docs = {k: [s] for k, s in SAMPLES.items()}
    if args.sources:
        docs.update(source_docs(args.sources, Tokenizer.from_file(args.tokenizer), args.stat_tokens))
    docs = {k: [unicodedata.normalize("NFC", d) for d in v] for k, v in docs.items()}  # as each tokenizer sees it
    starts, tccs = {}, {}
    if args.newmm:
        segment, t0 = newmm(), time.perf_counter()
        starts = {k: [word_starts(d, segment) for d in v] for k, v in docs.items()}
        thai_mb = sum(len(r.encode()) for v in docs.values() for d in v for r in THAI_WORDS.findall(d)) / 1e6
        out["newmm"] = {"thai_mb": thai_mb, "s": time.perf_counter() - t0}
        segment, t0 = tcc(), time.perf_counter()
        tccs = {k: [word_starts(d, segment) for d in v] for k, v in docs.items()}
        out["tcc"] = {"s": time.perf_counter() - t0}
        print(f"\nnewmm word starts: {thai_mb:.2f} MB of Thai runs in {out['newmm']['s']:.1f} s | TCC+ clusters in "
              f"{out['tcc']['s']:.1f} s")
    toks = {}
    for name, path in paths.items():
        raw, vocab, _ = vocab_bytes(path)
        tok, m = Tokenizer.from_file(path), raw["model"]
        unk = m.get("unk_id") if m["type"] == "Unigram" else tok.token_to_id(m.get("unk_token") or "")
        toks[name] = tok, vocab, unk
    for text, ds in docs.items():
        nb = sum(len(d.encode()) for d in ds)
        ws = sum(map(len, starts[text])) if starts else None
        out["texts"][text] = {"docs": len(ds), "bytes": nb, "word_starts": ws}
        print(f"\n[{text}] {len(ds):,} docs, {nb:,} bytes" + (f", {ws:,} newmm word starts" if starts else ""))
        cuts = []
        for name, (tok, vocab, unk) in toks.items():
            t0 = time.perf_counter()
            ids = [e.ids for e in tok.encode_batch_fast(ds, add_special_tokens=False)]
            dt = time.perf_counter() - t0
            back = tok.decode_batch(ids, skip_special_tokens=False)
            pieces = [[vocab[i] for i in x if i in vocab] for x in ids]  # no special tokens
            r = out["tokenizers"][name]["texts"][text] = {
                **text_stats(pieces, starts.get(text), tccs.get(text)), "encode_s": dt, "mb_per_s": nb / 1e6 / max(dt, 1e-9),
                "unk": sum(x.count(unk) for x in ids), "bad_docs": sum(a != b for a, b in zip(ds, back))}
            print(row(name, r, bool(starts)))
            first = pieces[0][: args.show]
            more = " ..." if r["tokens"] > len(first) else ""
            cuts.append(f"  {name:>9}: " + "\u2502".join(map(show, first)) + more)  # │ between tokens
        print("\n".join(cuts))
    val = [t for t in out["texts"] if t.startswith("val_v2 ")]
    if val:
        nb = sum(out["texts"][t]["bytes"] for t in val)
        print(f"\n[val_v2, all {len(val)} sources] {nb:,} bytes; encode_batch_fast on {os.cpu_count()} CPUs")
        for name, t in out["tokenizers"].items():
            r = {k: sum(t["texts"][x][k] for x in val) for k in ("tokens", "encode_s", "unk", "bad_docs")}
            t["val_v2"] = {**r, "bytes_per_token": nb / r["tokens"], "mb_per_s": nb / 1e6 / r["encode_s"]}
            print(f"  {name:>9} {r['tokens']:10,} tok {nb / r['tokens']:6.2f} B/tok | encode "
                  f"{t['val_v2']['mb_per_s']:5.1f} MB/s ({1000 / t['val_v2']['mb_per_s'] / 60:.1f} min/GB) | "
                  f"unk {r['unk']:,} | not round-trip {r['bad_docs']:,} docs")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    return out


def gate(out: dict, cand: str, base: str, ref: str, tolerance: float = 0.005) -> tuple[bool, list[str]]:
    """Does cand pass to replace base? From main()'s result with --sources (all of val_v2) and --newmm: no <|unk|>
    and every document decoding back exactly, on every text; at most base's val_v2 tokens x (1 + tolerance), and
    fewer than ref's; on each Thai source of val_v2, cleaner cuts than base: a smaller share of the Thai cuts cutting
    a mark off, a smaller share of the cuts between Thai letters inside a newmm word and inside a TCC+ cluster, no
    more cuts inside a character. Returns the verdict and one line per check."""
    assert "newmm" in out, "gate needs main(--newmm)"
    t, checks = out["tokenizers"], []
    for what, key in (("<unk> tokens", "unk"), ("documents that do not decode back", "bad_docs")):
        n = sum(r[key] for r in t[cand]["texts"].values())
        checks.append((f"{cand} {what}: {n:,} (all texts) == 0", n == 0))
    n = {k: t[k]["val_v2"]["tokens"] for k in (cand, base, ref)}
    checks += [(f"{cand} val_v2 tokens {n[cand]:,} <= {base} {n[base]:,} x {1 + tolerance:g} = "
                f"{n[base] * (1 + tolerance):,.0f}", n[cand] <= n[base] * (1 + tolerance)),
               (f"{cand} val_v2 tokens {n[cand]:,} < {ref} {n[ref]:,}", n[cand] < n[ref])]
    thai = [x for x in out["texts"] if x.startswith("val_v2 thai")]
    assert thai, "gate needs main(--sources): no Thai source of val_v2"
    for text in thai:
        c, b = t[cand]["texts"][text], t[base]["texts"][text]
        for what, key, of in (("marks cut off", "mark cut off", "thai cuts"),
                              ("cuts inside a word", "cut inside a word", "thai letter cuts"),
                              ("cuts inside a TCC", "cut inside a TCC", "thai letter cuts")):
            x, y = (r.get(key, 0) / max(r.get(of, 0), 1) for r in (c, b))
            checks.append((f"{text}: {what} {x:.2%} < {base} {y:.2%}", x < y))
        x, y = (r.get("inside a character", 0) for r in (c, b))
        checks.append((f"{text}: cuts inside a character {x:,} <= {base} {y:,}", x <= y))
    return all(ok for _, ok in checks), [f"{'ok  ' if ok else 'FAIL'} {what}" for what, ok in checks]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Thai on a Windows console
    main()
