"""scripts/prepare_data.py on a fake stream: --force-val-bin keeps an earlier build's val documents out of train;
notebooks/kaen_data_v2_kaggle.ipynb's cells against the same stream."""
import hashlib
import json
import os
import re
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
pytest.importorskip("datasets")
pytest.importorskip("tokenizers")
import prepare_data as pdata  # noqa: E402
import train_tokenizer as tt  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TOKJSON = os.path.join(ROOT, "tokenizer", "tokenizer.json")
BODY = {"thai": "ภาษาไทยเป็นภาษาราชการของประเทศไทย ", "english": "The quick brown fox jumps over the lazy dog. ",
        "python": "def f(x):\n    return x + 1\n", "thai_web": "ข่าวสารและบทความจากเว็บไซต์ไทย "}
WIKI = 30  # thai_web docs 0, 10, 20, ... come from th.wikipedia.org (SKIP_URL)


class Stream:  # what load_dataset(..., streaming=True) gives prepare_data: .shuffle(), then rows
    def __init__(self, rows):
        self.rows = rows

    def shuffle(self, seed, buffer_size):
        return self

    def __iter__(self):
        return iter(self.rows)


def fake_load(order):
    def load(repo, config, split, streaming):
        name = next(n for n, (r, c, _) in pdata.SOURCES.items() if (r, c) == (repo, config))
        docs = [f"{name} {i}: " + BODY[name] * 8 for i in range(300)]
        hosts = ["th.wikipedia.org" if i % 10 == 0 else "example.th" for i in range(300)] + ["example.th"] * 3
        rows = [{pdata.SOURCES[name][2]: d, "url": f"https://{h}/{i}"}
                for i, (d, h) in enumerate(zip(docs + [docs[3], "too short", "x" * 100_001], hosts))]
        return Stream(order(rows))
    return load


def build(monkeypatch, out, mb, order=lambda d: d, *extra, val_frac=0.1):
    monkeypatch.setattr(pdata, "load_dataset", fake_load(order))
    return pdata.main(["--out", str(out), f"--val-frac={val_frac}", *extra,
                       *(f"--{n.replace('_', '-')}-mb={mb}" for n in pdata.SOURCES)])


def docs_of(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read().split(pdata.DOC_SEP + "\n")[:-1]


def v1_val_bin(monkeypatch, tmp_path, val_frac=0.1):
    """A small "v1" build on the fake stream; returns its val.bin (as train_tokenizer.py --encode writes it) and the
    digests of its val documents."""
    names = sorted(build(monkeypatch, tmp_path / "v1", 0.03, val_frac=val_frac))
    tt.encode_to_bin(Tokenizer.from_file(TOKJSON), [str(tmp_path / "v1" / f"val_{n}.txt") for n in names],
                     str(tmp_path / "val.bin"))
    return tmp_path / "val.bin", {pdata.digest(d) for n in names for d in docs_of(tmp_path / "v1" / f"val_{n}.txt")}


def test_force_val_bin_keeps_v1_val_out_of_train(tmp_path, monkeypatch):
    val_bin, v1_val = v1_val_bin(monkeypatch, tmp_path)
    assert pdata.bin_doc_digests(str(val_bin), TOKJSON) == v1_val and len(v1_val) >= 6
    force = ["--force-val-bin", str(val_bin), "--tokenizer", TOKJSON]

    # same stream, bigger budget: v2 starts with v1's documents in v1's splits, nothing is forced
    v2 = build(monkeypatch, tmp_path / "v2", 0.06, lambda d: d, *force)
    for n in v2:
        for split in ("train", "val"):
            v1_docs = docs_of(tmp_path / "v1" / f"{split}_{n}.txt")
            assert docs_of(tmp_path / "v2" / f"{split}_{n}.txt")[:len(v1_docs)] == v1_docs
        assert not v2[n]["exhausted"] and v2[n]["forced"] == 0
    assert sum(s["force_seen"] for s in v2.values()) == len(v1_val)

    # a changed stream (whole sources, reversed): v1's val documents go to val, every other one keeps its rng split
    free = build(monkeypatch, tmp_path / "free", 1, lambda d: d[::-1])
    held = build(monkeypatch, tmp_path / "held", 1, lambda d: d[::-1], *force)
    assert all(s["exhausted"] for s in held.values()) and sum(s["force_seen"] for s in held.values()) == len(v1_val)
    for n in held:
        train, val = (docs_of(tmp_path / "free" / f"{split}_{n}.txt") for split in ("train", "val"))
        moved = [d for d in train if pdata.digest(d) in v1_val]
        assert docs_of(tmp_path / "held" / f"train_{n}.txt") == [d for d in train if pdata.digest(d) not in v1_val]
        assert sorted(docs_of(tmp_path / "held" / f"val_{n}.txt")) == sorted(val + moved)
        assert held[n]["forced"] == len(moved) and held[n]["docs"] == free[n]["docs"] == 300 - WIKI * (n == "thai_web")
        assert held[n]["skip_url"] == WIKI * (n == "thai_web")
        assert not any(d.startswith(("thai_web 0:", "thai_web 10:")) for d in train + val)
    assert sum(s["forced"] for s in held.values()) > 0


def test_data_v2_notebook_on_a_fake_stream(tmp_path, monkeypatch):
    """Every code cell of the notebook, with its paths in tmp_path, no git checkout, and a small fake build as v1."""
    val_bin, v1_val = v1_val_bin(monkeypatch, tmp_path)
    (tmp_path / "input" / "kaen-data-v1").mkdir(parents=True)
    shutil.copy(val_bin, tmp_path / "input" / "kaen-data-v1" / "val.bin")
    nb = json.load(open(os.path.join(ROOT, "notebooks", "kaen_data_v2_kaggle.ipynb"), encoding="utf-8"))
    settings, setup, build_cell = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    out, tmp = (tmp_path / d for d in ("out", "tmp"))
    out.mkdir()
    v1_sha = re.search(r'V1_VAL_SHA = "(\w+)"', setup).group(1)
    paths = f"{ROOT!r}, {out.as_posix()!r}, {tmp.as_posix()!r}"
    for old, new in {'"/tmp/Kaen", "/kaggle/working", "/tmp/kaen_data"': paths,
                     'subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)\n': "",
                     '"/kaggle/input/**/val.bin"': repr((tmp_path / "input").as_posix() + "/**/val.bin"),
                     v1_sha: hashlib.sha256(val_bin.read_bytes()).hexdigest()}.items():
        assert setup.count(old) == 1, old
        setup = setup.replace(old, new)
    ns = {}
    exec(settings, ns)
    assert set(ns["BUDGET_MB"]) == set(pdata.SOURCES)
    exec(setup, ns)
    ns["BUDGET_MB"] = {n: 0.06 for n in pdata.SOURCES}
    monkeypatch.setattr(pdata, "load_dataset", fake_load(lambda d: d))
    old = '"--tokenizer", TOKJSON,'
    assert build_cell.count(old) == 1
    exec(build_cell.replace(old, old + ' "--val-frac=0.1",'), ns)  # as the fake v1: a 1% split of ~250 docs is ~2

    m = json.load(open(out / "manifest.json"))
    assert m["train_order"] == ["english", "python", "thai", "thai_web"]
    assert not any(s["exhausted"] for s in m["sources"].values())
    assert m["stream_matches_v1"] and m["v1_val_seen"] == m["v1_val_docs"] == len(v1_val)
    assert (out / "val.bin").read_bytes() == val_bin.read_bytes()
    tok = Tokenizer.from_file(TOKJSON)
    for split, f in (("train", "train.bin"), ("val", "val_v2.bin")):  # as one train_tokenizer.py --encode of the files
        tt.encode_to_bin(tok, [str(tmp / "raw" / f"{split}_{n}.txt") for n in m["train_order"]], str(tmp / "ref.bin"))
        assert (out / f).read_bytes() == (tmp / "ref.bin").read_bytes()
        assert m["files"][f]["tokens"] == sum(s[f"{split}_tokens"] for s in m["sources"].values())
