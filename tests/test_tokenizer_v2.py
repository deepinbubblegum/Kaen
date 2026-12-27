"""Tokenizer v2, round 1 (CPU): train_tokenizer's PATTERNS / space cap / training-time word separator,
tokenizer_candidates.py (one sample of kaen-data-v2's text, B / C1 / C2 / D1), inspect_tokenizer --compare / --newmm,
and eval_full_val's bits per byte."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_full_val  # noqa: E402
import inspect_tokenizer as it  # noqa: E402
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
    <|eos|> after the file, in train.bin; val_v2.bin holds each source's documents val_repeat times."""
    tok = Tokenizer.from_file(TOKJSON)
    eos = tok.token_to_id("<|eos|>")
    enc = lambda ds: tok.encode("".join(d + "<|eos|>\n" for d in ds)).ids + [eos]  # noqa: E731
    train, val = {s: enc(d) for s, d in docs.items()}, {s: enc(d * val_repeat) for s, d in docs.items()}
    os.makedirs(path, exist_ok=True)
    for name, seg in (("train.bin", train), ("val_v2.bin", val)):
        np.array(sum(seg.values(), []), dtype=np.uint16).tofile(os.path.join(path, name))
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump({"train_order": list(docs), "sources": {
            s: {"train_tokens": len(train[s]), "val_tokens": len(val[s])} for s in docs}}, f)
    return {"train": train, "val": val}


def thirds(run: str) -> list[str]:
    """A stand-in word segmenter: three characters a word."""
    return [run[i : i + 3] for i in range(0, len(run), 3)]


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
    out = tc.main(["--data", str(tmp_path / "data"), "--out", str(tmp_path / "tok"), "--vocab-size", "300",
                   "--workers", "1", "--sample-mb", "1000"])
    assert list(out["candidates"]) == ["B", "C1", "C2", "D1"] and out["sample"]["thai"]["docs"] == 2
    assert out["newmm"]["thai_mb"] > 0 and json.load(open(tmp_path / "tok" / "candidates.json")) == out
    pre = {c: json.load(open(tmp_path / "tok" / c / "tokenizer.json", encoding="utf-8"))["pre_tokenizer"]
           for c in out["candidates"]}
    assert pre["D1"] == pre["C1"] != pre["C2"] and pre["B"]["pretokenizers"][0]["pattern"]["Regex"] == tt.PATTERNS["v1"]
    assert [p["pattern"]["Regex"] for p in pre["C1"]["pretokenizers"][:2]] == [tt.PATTERNS["c1"], "[ \\t]{16}"]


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
    out = it.main(["--sources", str(tmp_path), "--newmm", "--compare", f"A={TOKJSON}", f"A2={TOKJSON}",
                   "--json", str(tmp_path / "c.json")])
    assert list(out["tokenizers"]) == ["A", "A2"]
    assert out["tokenizers"]["A"]["texts"] == out["tokenizers"]["A2"]["texts"]
    texts = out["tokenizers"]["A"]["texts"]
    assert list(texts) == [*it.SAMPLES, *(f"val_v2 {s}" for s in DOCS)] and out["newmm"]["thai_mb"] > 0
    tok = Tokenizer.from_file(TOKJSON)
    for s, ds in DOCS.items():  # whole documents (>= --stat-tokens 200k: all 12 x 2), each encoded on its own
        r, meta = texts[f"val_v2 {s}"], out["texts"][f"val_v2 {s}"]
        assert meta["docs"] == 24 and r["tokens"] == 12 * sum(len(tok.encode(d, add_special_tokens=False).ids)
                                                             for d in ds)
        assert meta["bytes"] == 12 * sum(len(d.encode()) for d in ds)
        assert meta["bytes"] == pytest.approx(r["bytes_per_token"] * r["tokens"])
    assert texts["val_v2 thai"]["thai letter cuts"] > 0 and texts["val_v2 english"].get("word starts", 0) == 0
    assert json.load(open(tmp_path / "c.json", encoding="utf-8")) == json.loads(json.dumps(out))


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
def test_tokenizer_notebook_on_a_fake_kaen_data_v2(tmp_path):
    """Every code cell of notebooks/kaen_tokenizer_kaggle.ipynb: this repo as the clone, a fake kaen-data-v2 and a
    round-22-style results_DEV.json as the inputs; the scripts run for real (newmm included)."""
    pytest.importorskip("pythainlp")
    nb = json.load(open(os.path.join(ROOT, "notebooks", "kaen_tokenizer_kaggle.ipynb"), encoding="utf-8"))
    settings, setup, *steps = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inp, out = tmp_path / "input", tmp_path / "out"
    data = inp / "datasets" / "kaen-data-v2"
    fake_v2(data, val_repeat=30)
    rows = eval_full_val.source_rows(str(data / "val_v2.bin"), 257)
    (inp / "r22").mkdir()
    logged = {s: {"rows": len(r), "val/loss": 3.0, "val/acc": 0.4} for s, r in rows.items()}
    json.dump({"commit": "2b3d9de", "sources": {"gpu1": logged}}, open(inp / "r22" / "results_DEV.json", "w"))
    out.mkdir()
    paths = f"{ROOT!r}, {out.as_posix()!r}, {inp.as_posix()!r}"
    for old, new in {'"/tmp/Kaen", "/kaggle/working", "/kaggle/input"': paths,
                     'subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)\n': "",
                     'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pythainlp"], check=True)\n': ""
                     }.items():
        assert setup.count(old) == 1, old
        setup = setup.replace(old, new)
    ns = {}
    for src in (settings, setup, *steps):
        exec(src, ns)
    assert os.path.normpath(ns["V2_DIR"]) == os.path.normpath(data)
    bpb = json.load(open(out / "bpb_r22.json"))["gpu1"]
    assert list(bpb["sources"]) == list(DOCS) and 0 < bpb["total"]["val/bpb"] < 3.0 / math.log(2)
    cand = json.load(open(out / "tokenizers" / "candidates.json"))
    assert list(cand["candidates"]) == ["B", "C1", "C2", "D1"] and cand["newmm"]["thai_mb"] > 0
    for c in cand["candidates"]:
        assert os.path.exists(out / "tokenizers" / c / "tokenizer.json")
    cmp = json.load(open(out / "tokenizer_compare.json", encoding="utf-8"))
    assert list(cmp["tokenizers"]) == ["A", "B", "C1", "C2", "D1"] and "val_v2 thai_web" in cmp["texts"]
    assert all(cmp["tokenizers"][c]["texts"]["val_v2 thai"]["thai letter cuts"] > 0 for c in cmp["tokenizers"])
