"""Tokenizer v2, rounds 1-3 (CPU): train_tokenizer's PATTERNS / space cap / training-time word separator /
unigram_from / unigram_pruned (a Unicode Unigram with byte fallback), tokenizer_candidates.py (one sample of
kaen-data-v2's text, B / C1 / C2 / D1 / D2 / D3, --reuse), inspect_tokenizer --compare / --newmm (+ unk, round-trip,
encode speed, the bytes of each token) and gate(), reencode_data.py, and eval_full_val's bits per byte."""
import json
import math
import os
import shutil
import sys
import unicodedata

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_full_val  # noqa: E402
import inspect_tokenizer as it  # noqa: E402
import reencode_data as rd  # noqa: E402
import tokenizer_candidates as tc  # noqa: E402
import train_tokenizer as tt  # noqa: E402
from test_mtp import V, tiny  # noqa: E402

TOKJSON = os.path.join(ROOT, "tokenizer", "tokenizer.json")
DOCS = {  # stripped, as prepare_data writes documents
    "english": ["The water cycle moves water between the oceans and the air.", "In 1969, Apollo 11 landed."],
    "python": ["def f(x):\n    if x:\n        return x * 2\n    return 0", "import os\n\n\nprint(os.sep)"],
    "thai": ["กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย มีพื้นที่ ๑,๕๖๘ ตารางกิโลเมตร", "ช้างเอเชียเป็นสัตว์ใหญ่"],
    "thai_web": ["วันนี้อากาศหนาวมาก อย่าลืมพกเสื้อกันหนาว ค่าจ้างแช่แข็ง 555", "โปรนี้เหลือแค่ 199 บาทเท่านั้น!!"],
}


def fake_v2(path, docs=DOCS, val_repeat: int = 12) -> dict:
    """A kaen-data-v2 directory as prepare_data + train_tokenizer write it: per source "doc<|eos|>\\n" ... and one
    <|eos|> after the file, in train.bin; val_v2.bin holds each source's documents val_repeat times; val.bin (v1's
    in kaen-data-v2) the same tokens as val_v2.bin."""
    tok = Tokenizer.from_file(TOKJSON)
    eos = tok.token_to_id("<|eos|>")
    enc = lambda ds: tok.encode("".join(d + "<|eos|>\n" for d in ds)).ids + [eos]  # noqa: E731
    train, val = {s: enc(d) for s, d in docs.items()}, {s: enc(d * val_repeat) for s, d in docs.items()}
    os.makedirs(path, exist_ok=True)
    for name, seg in (("train.bin", train), ("val_v2.bin", val), ("val.bin", val)):
        np.array(sum(seg.values(), []), dtype=np.uint16).tofile(os.path.join(path, name))
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump({"train_order": list(docs), "sources": {
            s: {"train_tokens": len(train[s]), "val_tokens": len(val[s])} for s in docs}}, f)
    return {"train": train, "val": val}


def thirds(run: str) -> list[str]:
    """A stand-in word segmenter: three characters a word."""
    return [run[i : i + 3] for i in range(0, len(run), 3)]


def tiny_d3() -> Tokenizer:
    """A D3 on DOCS (word_sep at thirds): BPE 600 (it stops at 489), pruned to a 480-id Unicode Unigram."""
    seps = tc.word_separated([d for ds in DOCS.values() for d in ds] * 20, thirds)[0]
    bpe = tt.train(seps, 600, 2, "c1", 16, tt.WORD_SEP, show_progress=False)
    return tt.unigram_pruned(bpe, seps, 480, "c1", 16, tt.WORD_SEP, log=lambda line: None)


def texts_of(words) -> list[str]:
    """ByteLevel pre-tokens (or vocab strings) as text."""
    dec = it.byte_decoder()
    return [bytes(dec[c] for c in w).decode("utf-8", "ignore") for w in words]


def test_patterns_v1_is_the_shipped_tokenizer_c1_c2_cap_and_word_sep():
    shipped = json.load(open(TOKJSON, encoding="utf-8"))["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    assert tt.PATTERNS["v1"] == shipped
    text = "ปี ๒๕๖๗ (2024)\n" + " " * 20 + "x = 1" + " " * 40 + "# c"
    words = lambda name, cap: texts_of(w for w, _ in tt.pre_tokenizer(name, cap).pre_tokenize_str(text))  # noqa
    v1, c1, c2 = words("v1", None), words("c1", 16), words("c2", 16)
    assert v1[:3] == ["ปี", " ๒๕๖๗", " ("] and " " * 20 in v1 and " " * 39 in v1  # v1: Thai digits in the Thai run
    assert c1[:6] == ["ปี", " ", "๒", "๕", "๖", "๗"]  # c1: one Thai digit a token, like 0-9
    assert [len(w) for w in c1 if set(w) == {" "}] == [1, 16, 4, 1, 16, 16, 7]  # runs cut at 16 (20 = 16 + 4)
    assert c2[:3] == ["ปี", " ๒", "๕"] and " 1" in c2  # c2: the space joins the digit after it
    sep = tt.pre_tokenizer("c1", 16, tt.WORD_SEP).pre_tokenize_str("ค่าจ้าง\x1fแช่แข็ง เป็น\x1fการ์ตูน")
    assert texts_of(w for w, _ in sep) == ["ค่าจ้าง", "แช่แข็ง", " เป็น", "การ์ตูน"]  # split there, separator dropped


def test_word_sep_training_never_merges_across_a_word_and_encodes_plain_text():
    words = [["กิน", "ข้าว"], ["ข้าว", "กิน"], ["กิน", "น้ำ"]] * 40
    plain = tt.train([" ".join("".join(w) for w in words)], 400, 2, "c1", 16, show_progress=False)
    sep = tt.train([tt.WORD_SEP.join(x for w in words for x in w)], 400, 2, "c1", 16, tt.WORD_SEP,
                   show_progress=False)
    across = ("นข", "วก", "นน")  # กิน|ข้าว, ข้าว|กิน, กิน|น้ำ
    assert any("นข" in t for t in texts_of(plain.get_vocab()))  # plain BPE merges across the words
    assert not [t for t in texts_of(sep.get_vocab()) if any(a in t for a in across)]
    assert json.loads(sep.to_str())["pre_tokenizer"] == json.loads(plain.to_str())["pre_tokenizer"]
    for t in ("กินข้าว", "a\x1fb ข้าว\x1f"):  # the saved tokenizer: pure BPE on plain text, \x1f is just text
        assert sep.decode(sep.encode(t).ids) == t


def test_unigram_from_keeps_the_ids_and_viterbi_undoes_a_merge_by_rank():
    # words ab x100, bc x200 (so the merge b+c ranks first), c x300, a x1. Plain "abc": BPE merges b+c first (a|bc);
    # Viterbi on the word counts prefers ab|c
    words = ["ab"] * 100 + ["bc"] * 200 + ["c"] * 300 + ["a"]
    bpe = tt.train([tt.WORD_SEP.join(words)], 268, 2, "c1", 16, tt.WORD_SEP, show_progress=False)  # 2 merges
    uni = tt.unigram_from(bpe, [tt.WORD_SEP.join(words)], "c1", 16, tt.WORD_SEP)
    assert bpe.encode("abc").tokens == ["a", "bc"] and uni.encode("abc").tokens == ["ab", "c"]
    b, u = json.loads(bpe.to_str()), json.loads(uni.to_str())
    assert u["model"]["type"] == "Unigram" and u["model"]["unk_id"] is None and uni.get_vocab() == bpe.get_vocab()
    assert all(u[k] == b[k] for k in ("normalizer", "pre_tokenizer", "decoder", "added_tokens"))


def test_unigrams_have_no_unk_round_trip_every_byte_and_their_tokens_are_exactly_the_bytes(tmp_path):
    docs = [d for ds in DOCS.values() for d in ds] * 20
    bpe = tt.train(tc.word_separated(docs, thirds)[0], 400, 2, "c1", 16, tt.WORD_SEP, show_progress=False)
    uni = tt.unigram_from(bpe, tc.word_separated(docs, thirds)[0], "c1", 16, tt.WORD_SEP)
    uni3 = tiny_d3()
    chars = [*range(0x800), *(0x800 + k * 0x1000 for k in range(16) if k != 13), 0xD000,  # 3-byte leads E0-EF
             *(0x10000 + k * 0x40000 for k in range(4)), 0x10FFFF]  # 4-byte leads F0-F4
    text = ("class A:\n\tdef f(self):\r\n" + " " * 8 + "x = 1  \n\n\n" + " " * 40 + "return x\t\t# keep\n"
            + "".join(map(chr, chars)) + " 漢字 🙂 \u2028 ๒๕๖๗")
    assert set(text.encode()) == set(range(256)) - {0xC0, 0xC1, *range(0xF5, 256)}  # every byte UTF-8 can hold
    texts = {"all bytes": text, "thai": DOCS["thai"][0] + DOCS["thai_web"][0], "python": DOCS["python"][0] + "\n\t"
             + " " * 40 + "y = 1  \r\n\n", "rare": "漢字 🙂 \u2028 ሀ ꧁", "literal": "<0x41> <0xE0><0xB8> <0x4 <0xZZ>"}
    for name, tok in {"BPE": bpe, "ByteLevel Unigram": uni, "Unicode Unigram": uni3}.items():
        tok.save(str(tmp_path / "t.json"))
        _, vocab, special = it.vocab_bytes(str(tmp_path / "t.json"))
        lens = it.token_lengths(str(tmp_path / "t.json"))
        for k, t in texts.items():
            t = unicodedata.normalize("NFC", t)
            ids = tok.encode(t, add_special_tokens=False).ids  # a Unigram without unk_id raises on an unknown piece
            assert tok.decode(ids, skip_special_tokens=False) == t, (name, k)
            assert tok.encode_batch_fast([t], add_special_tokens=False)[0].ids == ids and 3 not in ids  # no <|unk|>
            assert b"".join(vocab[i] for i in ids) == t.encode(), (name, k)  # the bytes bits per byte counts
            assert sum(lens[i] for i in ids) == len(t.encode()) and not special & set(ids), (name, k)
    assert set(json.loads(uni.to_str())["model"]["vocab"][i][0] for i in range(266)) >= set(
        tt.pre_tokenizers.ByteLevel.alphabet())
    # D3: a character no piece covers is its UTF-8 bytes; literal "<0x41>" stays text (byte pieces score -1e9)
    assert uni3.encode("🙂").tokens == ["<0xF0>", "<0x9F>", "<0x99>", "<0x82>"]
    assert not {uni3.token_to_id(b) for b in tt.BYTE_PIECES} & set(uni3.encode("<0x41><0xE0>").ids)
    raw = json.loads(uni3.to_str())
    assert [uni3.id_to_token(i) for i in range(266)] == [*tt.SPECIAL_TOKENS, *tt.BYTE_PIECES]
    assert raw["model"]["byte_fallback"] and raw["model"]["unk_id"] == 3 and raw["added_tokens"] == json.loads(
        bpe.to_str())["added_tokens"]
    assert "ByteLevel" not in json.dumps(raw["pre_tokenizer"]) and raw["pre_tokenizer"]["pretokenizers"] == json.loads(
        bpe.to_str())["pre_tokenizer"]["pretokenizers"][:-1]  # C1's splits, on characters


def test_unigram_pruned_drops_the_pieces_the_text_needs_least_down_to_the_exact_size():
    # abcd x100, ab x50, xy x30: BPE (4 merges) learns ab, abc or cd on the way to abcd, and xy. 398 ids pruned to
    # 396 drops the step to abcd (no use left: loss 0) and xy (the fewest uses)
    text = tt.WORD_SEP.join(["abcd"] * 100 + ["ab"] * 50 + ["xy"] * 30)
    seed = tt.train([text], 270, 2, "c1", 16, tt.WORD_SEP, show_progress=False)
    logs = []
    uni = tt.unigram_pruned(seed, [text], 396, "c1", 16, tt.WORD_SEP, log=logs.append)
    v = uni.get_vocab()
    assert uni.get_vocab_size() == 396 and len(logs) == 2 and logs[0].endswith("dropping 2")
    assert sorted(p for p, i in v.items() if i >= 266 and len(p) > 1) == ["ab", "abcd"]
    assert all(chr(b) in v for b in range(128))  # single characters are never dropped, used or not
    assert uni.encode("abcd xy abc").tokens == ["abcd", " ", "x", "y", " ", "ab", "c"]
    logp = {"a": -1.0, "b": -1.0, "ab": -1.5, "cd": -1.0, "abcd": -0.1}
    assert tt.split_score("abcd", logp, 4) == -2.5 and tt.split_score("a", logp, 4) == -math.inf  # ab|cd; nothing
    with pytest.raises(AssertionError, match="not enough pieces"):  # 266 + the 128 ASCII characters > 390
        tt.unigram_pruned(seed, [text], 390, "c1", 16, tt.WORD_SEP, log=logs.append)


def test_unigram_pruned_d3b_no_ascii_bytes_added_pieces_compete_and_protected_pieces_stay():
    base = tt.WORD_SEP.join(["abcd"] * 100 + ["ab"] * 50 + ["xy"] * 30)
    seed = tt.train([base], 270, 2, "c1", 16, tt.WORD_SEP, show_progress=False)  # merges ab, abc or cd, abcd, xy
    text = tt.WORD_SEP.join([base, *["€"] * 40, *["😀"] * 3])  # € (3 bytes) 40 times, 😀 (4 bytes) only 3
    logs = []
    kw = dict(log=logs.append, byte_pieces=tt.HIGH_BYTES, add_pieces=["€", "ab", "€"], protect=("  ",))
    uni = tt.unigram_pruned(seed, [text], 2000, "c1", 16, tt.WORD_SEP, **kw)  # room for every piece
    v = uni.get_vocab()
    assert [uni.id_to_token(i) for i in range(138)] == [*tt.SPECIAL_TOKENS, *tt.HIGH_BYTES]  # no <0x00>-<0x7F>
    assert "€" in v and "😀" not in v and "  " in v and "abcd" in v and all(chr(b) in v for b in range(128))
    assert any(x.startswith("  1 pieces join") for x in logs)  # ab is a piece already, € once
    s = "abcd € 😀 <0x41> A"
    enc = uni.encode(s)
    assert uni.decode(enc.ids) == s and enc.tokens.count("€") == 1  # one token, not three bytes
    assert [t for t in enc.tokens if t.startswith("<0x")] == ["<0xF0>", "<0x9F>", "<0x98>", "<0x80>"]  # 😀: bytes
    # room for two of abcd / the BPE step to it / xy / €: € (40 x its 3 bytes at the lowest score) and abcd stay
    small = tt.unigram_pruned(seed, [text], 138 + 128 + 1 + 2, "c1", 16, tt.WORD_SEP, **kw)
    assert small.get_vocab_size() == 269 and {"€", "abcd", "  "} <= set(small.get_vocab()) and "xy" not in small.get_vocab()
    with pytest.raises(AssertionError, match="would be <|unk|>"):  # no ASCII byte pieces and no piece for "A"
        tt.unicode_unigram(["b"], [0.0], byte_pieces=tt.HIGH_BYTES)


def test_cuts_inside_a_tcc_and_tcc_counts():
    # กิ|นข้|าว: TCC+ กิ|น|ข้า|ว starts at 2, 3, 6; the cut at 5 (ข้|า) is inside one, the cut at 2 is not
    c = it.cut_stats([x.encode() for x in ("กิ", "นข้", "าว")], tccs={2, 3, 6})
    assert c["thai letter cuts"] == 2 and c["cut inside a TCC"] == 1 and "cut inside a word" not in c
    pytest.importorskip("pythainlp")
    assert it.tcc()("เมื่อกินข้าว") == ["เมื่อ", "กิ", "น", "ข้า", "ว"]  # TCC+: plain tcc cuts เมื|่|อ
    assert it.word_starts("ab เมื่อกินข้าว ๑๒", it.tcc()) == {8, 10, 11, 14}
    texts = ["เมื่อ\x1fกิน ab", "เมื่อ"]  # Thai letter runs only; single characters left out
    assert tc.tcc_counts(texts) == tc.tcc_counts(texts, workers=2) == {"เมื่อ": 2, "กิ": 1}


def test_sample_docs_draws_whole_documents_seeded_and_alike_per_source(tmp_path):
    many = {s: [f"{d} {i}" for i in range(150) for d in ds] for s, ds in DOCS.items()}  # 300 docs a source
    fake_v2(tmp_path, many, val_repeat=1)
    everything = tc.sample_docs(str(tmp_path), TOKJSON, 1e9, 0)
    assert everything == many  # p = 1: every document, decoded and stripped as written
    a, b = tc.sample_docs(str(tmp_path), TOKJSON, 0.01, 7), tc.sample_docs(str(tmp_path), TOKJSON, 0.01, 7)
    assert a == b and a != tc.sample_docs(str(tmp_path), TOKJSON, 0.01, 8)
    total = sum(len(d.encode()) for ds in many.values() for d in ds)
    for s, ds in a.items():  # the same probability for every document of every source, in file order
        assert ds == [d for d in many[s] if d in set(ds)]
        share, want = sum(len(d.encode()) for d in ds) / 1e4, sum(len(d.encode()) for d in many[s]) / total
        assert abs(share - want) < 0.15, (s, share, want)


def test_word_separated_marks_thai_letters_only():
    docs, speed = tc.word_separated(["abc กินข้าวเย็น ๑๒ def", "no thai"], thirds)
    assert docs == ["abc กิน\x1fข้า\x1fวเย\x1f็น ๑๒ def", "no thai"]
    assert speed["thai_mb"] == len("กินข้าวเย็น".encode()) / 1e6 and speed["workers"] == 1
    pytest.importorskip("pythainlp")
    assert tc.word_separated(["ค่าจ้างแช่แข็ง"])[0] == ["ค่าจ้าง\x1fแช่แข็ง"]  # newmm itself


def test_candidates_train_on_one_sample_and_d1_saves_the_c1_pre_tokenizer(tmp_path, monkeypatch):
    fake_v2(tmp_path / "data")
    monkeypatch.setattr(tc, "newmm", lambda: thirds)
    monkeypatch.setattr(tc, "tcc", lambda: thirds)
    args = ["--data", str(tmp_path / "data"), "--vocab-size", "600", "--workers", "1", "--sample-mb", "1000"]
    out = tc.main([*args, "--out", str(tmp_path / "tok")])
    assert list(out["candidates"]) == ["B", "C1", "C2", "D1", "D2", "D3", "D3b"] and out["sample"]["thai"]["docs"] == 2
    assert out["newmm"]["thai_mb"] > 0 and json.load(open(tmp_path / "tok" / "candidates.json")) == out
    pre = {c: json.load(open(tmp_path / "tok" / c / "tokenizer.json", encoding="utf-8"))["pre_tokenizer"]
           for c in out["candidates"]}
    assert pre["D1"] == pre["C1"] != pre["C2"] and pre["B"]["pretokenizers"][0]["pattern"]["Regex"] == tt.PATTERNS["v1"]
    assert [p["pattern"]["Regex"] for p in pre["C1"]["pretokenizers"][:2]] == [tt.PATTERNS["c1"], "[ \\t]{16}"]
    d1, d2 = (Tokenizer.from_file(str(tmp_path / "tok" / c / "tokenizer.json")) for c in ("D1", "D2"))
    assert pre["D2"] == pre["D1"] and d2.get_vocab() == d1.get_vocab()
    assert out["candidates"]["D2"]["unused_tokens"] >= 10  # the special tokens at least
    assert json.load(open(tmp_path / "tok" / "D2" / "tokenizer.json", encoding="utf-8"))["model"]["type"] == "Unigram"
    d3 = json.load(open(tmp_path / "tok" / "D3" / "tokenizer.json", encoding="utf-8"))  # seed 900: BPE stops < 600
    assert d3["model"]["type"] == "Unigram" and d3["model"]["byte_fallback"] and out["candidates"]["D3"]["seed_tokens"]
    assert pre["D3"]["pretokenizers"] == pre["C1"]["pretokenizers"][:-1] and len(d3["model"]["vocab"]) <= 600
    d3b = json.load(open(tmp_path / "tok" / "D3b" / "tokenizer.json", encoding="utf-8"))
    vocab = [p for p, _ in d3b["model"]["vocab"]]
    assert vocab[:138] == [*tt.SPECIAL_TOKENS, *tt.HIGH_BYTES] and "  " in vocab and pre["D3b"] == pre["D3"]
    assert len(vocab) <= 600

    shutil.copytree(tmp_path / "tok", tmp_path / "r1", ignore=shutil.ignore_patterns("D2"))  # round 1: no D2
    again = tc.main([*args, "--out", str(tmp_path / "tok2"), "--candidates", "C1", "D1", "D2",
                     "--reuse", str(tmp_path / "r1")])  # C1 and D1 copied; D2 built again from D1, the same
    assert [c.get("reused") for c in again["candidates"].values()] == [
        os.path.join(str(tmp_path / "r1"), c, "tokenizer.json") for c in ("C1", "D1")] + [None]
    for c in ("C1", "D1", "D2"):
        assert (tmp_path / "tok2" / c / "tokenizer.json").read_bytes() == (tmp_path / "tok" / c / "tokenizer.json"
                                                                            ).read_bytes()
    with pytest.raises(SystemExit, match="was trained on sample"):  # another sample: no reuse
        fake_v2(tmp_path / "other", {k: [d + " x" for d in ds] for k, ds in DOCS.items()})
        tc.main([*args, "--data", str(tmp_path / "other"), "--out", str(tmp_path / "tok3"), "--reuse",
                 str(tmp_path / "tok")])
    with pytest.raises(SystemExit):  # D2 needs D1 before it
        tc.main([*args, "--out", str(tmp_path / "tok4"), "--candidates", "D2"])


def test_inspect_show_control_chars_word_cuts_and_compare(tmp_path, monkeypatch):
    assert [it.show(x) for x in (b"\x0b", "\u2028".encode(), b" \n\t", b"\xe0\xb8", "ก\x1f".encode())] == [
        "\\x0b", "\\u2028", "␣↵→", "<e0b8>", "ก\\x1f"]  # no raw line breaks in the log
    starts = it.word_starts("ab กินข้าว ๑๒", thirds)
    assert starts == {6, 9}  # ข้า at 6, ว at 9 (Thai letters only: the digits are left to the digit rules)
    # Thai cuts at chars 4, 6, 8 and 12
    c = it.cut_stats([t.encode() for t in ("ab", " ก", "ิน", "ข้", "าว", " ", "๑", "๒")], starts)
    assert (c["thai cuts"], c["mark cut off"], c["thai letter cuts"], c["word start kept"], c["cut inside a word"],
            c["word starts"]) == (4, 1, 3, 1, 2, 2)  # 6 kept, 4 and 8 inside a word; ๑|๒ is not between letters
    fake_v2(tmp_path)
    monkeypatch.setattr(it, "newmm", lambda: thirds)
    tok = Tokenizer.from_file(TOKJSON)
    tt.unigram_from(tok, [d for ds in DOCS.values() for d in ds], "v1").save(str(tmp_path / "u.json"))
    tiny_d3().save(str(tmp_path / "u3.json"))
    out = it.main(["--sources", str(tmp_path), "--newmm", "--compare", f"A={TOKJSON}", f"A2={TOKJSON}",
                   f"U={tmp_path / 'u.json'}", f"U3={tmp_path / 'u3.json'}", "--json", str(tmp_path / "c.json")])
    assert list(out["tokenizers"]) == ["A", "A2", "U", "U3"] and it.vocab_bytes(str(tmp_path / "u.json"))[1:] == \
        it.vocab_bytes(TOKJSON)[1:]  # Unigram's [[piece, score]] vocab read as {id: bytes}
    assert out["tokenizers"]["U3"]["texts"]["val_v2 thai"].get("inside a character", 0) == 0  # whole characters
    timing = ("encode_s", "mb_per_s")
    strip = lambda name: {t: {k: v for k, v in r.items() if k not in timing}  # noqa: E731
                          for t, r in out["tokenizers"][name]["texts"].items()}
    assert strip("A") == strip("A2")
    for name, t in out["tokenizers"].items():  # nothing lost: no <unk>, every document decodes back exactly
        assert t["val_v2"]["unk"] == t["val_v2"]["bad_docs"] == 0 and t["val_v2"]["mb_per_s"] > 0
        assert t["val_v2"]["tokens"] == sum(t["texts"][f"val_v2 {s}"]["tokens"] for s in DOCS)
    texts = out["tokenizers"]["A"]["texts"]
    assert list(texts) == [*it.SAMPLES, *(f"val_v2 {s}" for s in DOCS)] and out["newmm"]["thai_mb"] > 0
    for s, ds in DOCS.items():  # whole documents (--stat-tokens 0: all 12 x 2), each encoded on its own
        r, meta = texts[f"val_v2 {s}"], out["texts"][f"val_v2 {s}"]
        assert meta["docs"] == 24 and r["tokens"] == 12 * sum(len(tok.encode(d, add_special_tokens=False).ids)
                                                             for d in ds)
        assert meta["bytes"] == 12 * sum(len(d.encode()) for d in ds)
        assert meta["bytes"] == pytest.approx(r["bytes_per_token"] * r["tokens"])
    assert texts["val_v2 thai"]["thai letter cuts"] > 0 and texts["val_v2 english"].get("word starts", 0) == 0
    assert json.load(open(tmp_path / "c.json", encoding="utf-8")) == json.loads(json.dumps(out))
    first = it.source_docs(str(tmp_path), tok, 1)  # --stat-tokens counts tokens: the first document is enough
    assert [len(v) for v in first.values()] == [1] * len(DOCS)


def test_gate_passes_only_a_candidate_that_loses_nothing_stays_small_and_cuts_thai_cleaner():
    def tok(n, unk=0, bad=0, off=10, inside=30, chars=5, tcc=8):
        thai = {"unk": unk, "bad_docs": bad, "thai cuts": 100, "mark cut off": off, "thai letter cuts": 100,
                "cut inside a word": inside, "inside a character": chars, "cut inside a TCC": tcc}
        return {"val_v2": {"tokens": n}, "texts": {"python": {"unk": 0, "bad_docs": 0}, "val_v2 thai": thai,
                                                   "val_v2 thai_web": dict(thai)}}

    def out(a=1000, **d3):
        return {"newmm": {}, "texts": {"python": {}, "val_v2 thai": {}, "val_v2 thai_web": {}},
                "tokenizers": {"A": tok(a), "D2": tok(990), "D3": tok(**{"n": 994, "off": 5, "inside": 20,
                                                                         "chars": 0, "tcc": 2, **d3})}}
    ok, lines = it.gate(out(), "D3", "D2", "A")  # 994 <= 990 x 1.005 = 994.95: within the tolerance
    assert ok and len(lines) == 4 + 2 * 4 and all(line.startswith("ok") for line in lines)
    assert sum("cuts inside a TCC" in line for line in lines) == 2  # one line per Thai source
    for change in ({"n": 995}, {"a": 994}, {"unk": 1}, {"bad": 1}, {"off": 10}, {"inside": 30}, {"chars": 6},
                   {"tcc": 8}):
        ok, lines = it.gate(out(**change), "D3", "D2", "A")
        assert not ok and sum(line.startswith("FAIL") for line in lines) >= 1, change
    assert it.gate(out(), "D3", "D2", "A", tolerance=0.001)[0] is False  # 994 > 990.99
    with pytest.raises(AssertionError, match="newmm"):
        it.gate({k: v for k, v in out().items() if k != "newmm"}, "D3", "D2", "A")


def test_reencode_keeps_every_document_in_its_file_and_source(tmp_path):
    old = fake_v2(tmp_path / "v2", val_repeat=3)
    d3, a = tiny_d3(), Tokenizer.from_file(TOKJSON)
    d3.save(str(tmp_path / "d3.json"))
    out, tmp = tmp_path / "out", tmp_path / "tmp"
    m = rd.main(["--data", str(tmp_path / "v2"), "--tokenizer", str(tmp_path / "d3.json"), "--out", str(out),
                 "--tmp", str(tmp)])
    assert sorted(os.listdir(out)) == ["manifest.json", "tokenizer.json", "train.bin", "val.bin", "val_v2.bin"]
    assert os.listdir(tmp) == [] and (out / "tokenizer.json").read_bytes() == (tmp_path / "d3.json").read_bytes()
    assert json.load(open(out / "manifest.json")) == m and m["train_order"] == list(DOCS)
    for fname, key, segs in (("train.bin", "train_tokens", old["train"]), ("val_v2.bin", "val_tokens", old["val"])):
        new = np.fromfile(out / fname, dtype=np.uint16)
        sizes = [m["sources"][s][key] for s in DOCS]
        assert sum(sizes) == len(new) == m["files"][fname]["tokens"] and m["files"][fname]["sha256"] == rd.sha256(
            out / fname)
        for s, seg in zip(DOCS, np.split(new, np.cumsum(sizes)[:-1])):  # each source: the same text, one last <|eos|>
            assert seg[-1] == d3.token_to_id("<|eos|>") != seg[-2]
            assert d3.decode(seg.tolist(), skip_special_tokens=False) == a.decode(segs[s], skip_special_tokens=False)
            assert m["reencode"]["pieces"][f"{fname} {s}"]["old_tokens"] == len(segs[s])
    v1 = np.fromfile(tmp_path / "v2" / "val.bin", dtype=np.uint16).tolist()
    assert d3.decode(np.fromfile(out / "val.bin", dtype=np.uint16).tolist(), skip_special_tokens=False) == a.decode(
        v1, skip_special_tokens=False) and list(m["reencode"]["pieces"])[-1] == "val.bin val"
    assert m["reencode"]["from"]["tokenizer_sha256"] == rd.sha256(TOKJSON) and m["reencode"]["tokenizer_sha256"] == \
        rd.sha256(tmp_path / "d3.json")
    rows = eval_full_val.source_rows(str(out / "val_v2.bin"), 9)  # what the training code reads
    assert list(rows) == list(DOCS) and all(len(r) == m["sources"][s]["val_tokens"] // 9 for s, r in rows.items())
    with pytest.raises(AssertionError, match="is in the ids of tokenizer"):  # out is D3's ids, not A's
        rd.main(["--data", str(out), "--tokenizer", TOKJSON, "--out", str(tmp_path / "out2"), "--tmp", str(tmp)])
    again = rd.main(["--data", str(out), "--from", str(tmp_path / "d3.json"), "--tokenizer", TOKJSON, "--out",
                     str(tmp_path / "back"), "--tmp", str(tmp)])  # back to A: the very same files
    for fname in ("train.bin", "val_v2.bin", "val.bin"):
        assert (tmp_path / "back" / fname).read_bytes() == (tmp_path / "v2" / fname).read_bytes()
    assert again["reencode"]["from"]["reencode"]["tokenizer_sha256"] == rd.sha256(tmp_path / "d3.json")
    moved = Tokenizer(tt.models.Unigram([("<|unk|>", 0.0), ("a", -1.0)], 0, False))
    moved.add_special_tokens(tt.SPECIAL_TOKENS)  # <|pad|> at id 2
    moved.save(str(tmp_path / "moved.json"))
    with pytest.raises(AssertionError, match=r"<\|pad\|>: id 2, was 0"):
        rd.main(["--data", str(tmp_path / "v2"), "--tokenizer", str(tmp_path / "moved.json"), "--out",
                 str(tmp_path / "out2"), "--tmp", str(tmp)])


def test_bits_per_byte_from_a_checkpoint_and_from_logged_losses(tmp_path, monkeypatch):
    fake_v2(tmp_path, val_repeat=30)
    model, L = tiny(0), 257
    stream = np.fromfile(tmp_path / "val_v2.bin", dtype=np.uint16) % V  # ids the tiny test model knows
    stream.astype(np.uint16).tofile(tmp_path / "val_v2.bin")
    torch.save({"model": model.state_dict(), "step": 1, "config": {
        "model": {"vocab_size": V, "d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
                  "max_seq_len": 256, "mtp_depth": 0}, "train": {"seq_len": L - 1, "batch_size": 3, "seed": 0},
        "data": {}}}, tmp_path / "ckpt.pt")
    monkeypatch.setattr(sys, "argv", ["eval_full_val.py", str(tmp_path / "ckpt.pt"), "--amp-dtype", "fp32",
                                      "--sources", str(tmp_path), "--json", str(tmp_path / "m.json")])
    eval_full_val.main()
    got = json.load(open(tmp_path / "m.json"))[str(tmp_path / "ckpt.pt")]
    lens = np.array(it.token_lengths(TOKJSON))
    rows = {s: r.numpy().astype(np.int64) & 0xFFFF
            for s, r in eval_full_val.source_rows(str(tmp_path / "val_v2.bin"), L).items()}
    for s, r in got.items():
        nb = int(lens[rows[s][:, 1:]].sum())
        assert r["bytes"] == nb and r["targets"] == len(rows[s]) * (L - 1) > 0
        assert r["val/bpb"] == pytest.approx(r["val/loss"] * r["targets"] / (nb * math.log(2)), rel=1e-9)

    logged = {"commit": "2b3d9de", "sources": {"gpu1": {s: {"rows": r["rows"], "val/loss": r["val/loss"],
                                                            "val/acc": r["val/acc"]} for s, r in got.items()}}}
    json.dump(logged, open(tmp_path / "results_DEV.json", "w"))
    monkeypatch.setattr(sys, "argv", ["eval_full_val.py", "--bpb-from", str(tmp_path / "results_DEV.json"),
                                      "--sources", str(tmp_path), "--json", str(tmp_path / "b.json")])
    eval_full_val.main()
    b = json.load(open(tmp_path / "b.json"))["gpu1"]
    for s, r in got.items():  # no model: the same bits per byte from the logged loss
        assert b["sources"][s]["val/bpb"] == pytest.approx(r["val/bpb"], rel=1e-9)
    n = sum(r["targets"] for r in got.values())
    assert b["total"]["val/loss"] == pytest.approx(sum(r["val/loss"] * r["targets"] for r in got.values()) / n)
    assert b["total"]["val/bpb"] == pytest.approx(
        sum(r["val/loss"] * r["targets"] for r in got.values()) / (sum(r["bytes"] for r in got.values()) * math.log(2)))



@pytest.mark.slow  # Python processes that import torch / tokenizers, a newmm process pool: ~10-30 s
@pytest.mark.parametrize("prev", [True, False], ids=["round-3-attached", "no-round-3"])
def test_tokenizer_notebook_on_a_fake_kaen_data_v2(tmp_path, prev):
    """Every code cell of notebooks/kaen_tokenizer_kaggle.ipynb (round 4): this repo as the clone, a fake kaen-data-v2
    and (prev) a round-3-style output as the inputs; the scripts run for real (newmm and TCC+ included)."""
    pytest.importorskip("pythainlp")
    nb = json.load(open(os.path.join(ROOT, "notebooks", "kaen_tokenizer_kaggle.ipynb"), encoding="utf-8"))
    settings, setup, *steps = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inp, out, tmp = tmp_path / "input", tmp_path / "out", tmp_path / "tmp"
    data, old = inp / "datasets" / "kaen-data-v2", inp / "notebooks" / "kaen-tokenizer-kaggle" / "tokenizers"
    fake_v2(data, val_repeat=30)
    if prev:  # round 3's output: D1, D2, D3 on the notebook's sample, and its re-encode (not kaen-data-v2)
        tc.main(["--data", str(data), "--out", str(old), "--sample-mb", "400", "--seed", "1338", "--workers", "1",
                 "--candidates", "D1", "D2", "D3"])
        rd.main(["--data", str(data), "--tokenizer", str(old / "D2" / "tokenizer.json"), "--out",
                 str(inp / "datasets" / "kaen-data-v2-d2"), "--tmp", str(tmp_path / "tmp3")])
    out.mkdir()
    paths = f"{ROOT!r}, {out.as_posix()!r}, {inp.as_posix()!r}, {tmp.as_posix()!r}"
    for a, b in {'"/tmp/Kaen", "/kaggle/working", "/kaggle/input", "/tmp/kaen_reencode"': paths,
                 'subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)\n': "",
                 'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pythainlp"], check=True)\n': ""
                 }.items():
        assert setup.count(a) == 1, a
        setup = setup.replace(a, b)
    ns = {}
    for src in (settings, setup, *steps):
        exec(src, ns)
    assert os.path.normpath(ns["V2_DIR"]) == os.path.normpath(data)
    assert ns["PREV_DIR"] is None if not prev else os.path.normpath(ns["PREV_DIR"]) == os.path.normpath(old)
    cand = json.load(open(out / "tokenizers" / "candidates.json"))
    assert list(cand["candidates"]) == ["D1", "D2", "D3", "D3b"]
    assert [bool(c.get("reused")) for c in cand["candidates"].values()] == [prev, prev, prev, False]
    for c in ("D1", "D2", "D3") if prev else ():
        assert (out / "tokenizers" / c / "tokenizer.json").read_bytes() == (old / c / "tokenizer.json").read_bytes()
    cmp = json.load(open(out / "tokenizers" / "compare.json", encoding="utf-8"))
    assert list(cmp["tokenizers"]) == ["A", "D2", "D3", "D3b"] and "val_v2 thai_web" in cmp["texts"] and "tcc" in cmp
    for t in cmp["tokenizers"].values():
        assert t["texts"]["val_v2 thai"]["thai letter cuts"] > 0 and t["val_v2"]["mb_per_s"] > 0
        assert t["val_v2"]["unk"] == t["val_v2"]["bad_docs"] == 0
    assert all("cut inside a TCC" in t["texts"]["val_v2 thai"] for t in cmp["tokenizers"].values())
    g = json.load(open(out / "tokenizers" / "gate.json"))
    assert g["winner"] == ns["WINNER"] == ("D3b" if g["passed"] else "D2") and g["checks"] == ns["CHECKS"]
    assert sum("inside a TCC" in c for c in g["checks"]) == 2 and not tmp.exists()  # the text stayed out of OUT
    if not g["passed"]:  # nothing re-encoded: kaen-data-v2-d2 exists already
        assert os.listdir(out) == ["tokenizers"]
        return
    assert sorted(os.listdir(out)) == ["manifest.json", "tokenizer.json", "tokenizers", "train.bin", "val.bin",
                                       "val_v2.bin"]
    assert (out / "tokenizer.json").read_bytes() == (out / "tokenizers" / "D3b" / "tokenizer.json").read_bytes()
    m = json.load(open(out / "manifest.json"))
    assert m["reencode"]["tokenizer_sha256"] == rd.sha256(out / "tokenizer.json") and m["train_order"] == list(DOCS)
