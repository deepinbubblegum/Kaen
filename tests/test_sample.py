"""scripts/sample.py (KV-cached sampling on the CPU) and scripts/inspect_tokenizer.py (the current tokenizer's cuts)."""
import json
import os
import sys

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import inspect_tokenizer as it  # noqa: E402
import sample  # noqa: E402
from test_mtp import V  # noqa: E402

from kaen.models.mtp import MTPLM  # noqa: E402

TOKJSON = os.path.join(ROOT, "tokenizer", "tokenizer.json")


def fake_data_v2(path) -> tuple[dict, dict]:
    """A kaen-data-v2 directory with a val_v2.bin of two sources (each one document + <|eos|>) and its manifest."""
    tok = Tokenizer.from_file(TOKJSON)
    texts, eos = {"thai": "ช้างเอเชียเป็นสัตว์ใหญ่", "python": "def f(x):\n    return x"}, tok.token_to_id("<|eos|>")
    seg = {k: tok.encode(t).ids + [eos] for k, t in texts.items()}
    os.makedirs(path, exist_ok=True)
    np.array(sum(seg.values(), []), dtype=np.uint16).tofile(os.path.join(path, "val_v2.bin"))
    with open(os.path.join(path, "manifest.json"), "w") as f:
        json.dump({"train_order": list(seg), "sources": {k: {"val_tokens": len(v)} for k, v in seg.items()}}, f)
    return texts, seg


def tiny_ckpt(path, seq_len: int = 48) -> None:
    """A random 32768-token model (the tokenizer's ids) saved as a trainer checkpoint."""
    torch.manual_seed(0)
    cfg = {"vocab_size": 32768, "d_model": 16, "n_layers": 2, "n_heads": 2, "n_kv_heads": 1, "max_seq_len": 64}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model": MTPLM(**cfg).state_dict(), "step": 7, "config": {"model": cfg, "train": {"seq_len": seq_len}}},
               path)


def test_greedy_with_the_kv_cache_is_the_argmax_of_a_full_forward():
    torch.manual_seed(0)
    model = MTPLM(V, 32, 3, 4, 2, max_seq_len=64, value_residual=True).eval()
    ids, got = [5, 17, 3, 9], sample.generate(model, [5, 17, 3, 9], 20, eos=-1, temperature=0)
    ref = list(ids)
    with torch.no_grad():
        for _ in range(20):
            ref.append(int(model.lm_head(model.norm(model.trunk(torch.tensor([ref]))))[0, -1].argmax()))
    assert got == ref[len(ids):]
    assert sample.generate(model, ids, 20, eos=got[0], temperature=0) == []  # <|eos|> ends the sample, unwritten
    a, b = (sample.generate(model, ids, 20, eos=-1, seed=7) for _ in range(2))
    assert a == b and len(a) == 20  # a seed is one sample


def test_pick_keeps_the_top_k_and_the_top_p_mass():
    logits, gen = torch.tensor([0.4, 0.3, 0.2, 0.1]).log(), torch.Generator().manual_seed(0)
    plain = {"temperature": 1.0, "top_k": 0, "top_p": 1.0}
    draw = lambda **kw: {sample.pick(logits, gen=gen, **{**plain, **kw})  # noqa: E731
                         for _ in range(300)}
    assert draw() == {0, 1, 2, 3} and draw(top_k=2) == {0, 1} and draw(top_p=0.5) == {0, 1}
    assert draw(top_p=0.4) == draw(top_p=0.0) == draw(top_k=1) == draw(temperature=0) == {0}  # the top token stays


def test_main_samples_the_standard_prompts_within_the_context(tmp_path, capsys):
    tiny_ckpt(tmp_path / "ckpt.pt")
    got = sample.main([str(tmp_path / "ckpt.pt"), "--kinds", "thai,python", "--n", "2", "--max-new-tokens", "100",
                       "--json", str(tmp_path / "s.json")])
    tok = Tokenizer.from_file(TOKJSON)
    assert [s["kind"] for s in got] == ["thai"] * 4 + ["python"] * 4
    assert [s["seed"] for s in got] == list(range(1338, 1346))
    for s in got:  # <|eos|> + prompt + sample fill the 48 positions it was trained on
        room = 48 - 1 - len(tok.encode(s["prompt"]).ids)
        assert s["tokens"] == room and s["stop"] == f"{room} tokens (context full)", s
    assert json.load(open(tmp_path / "s.json", encoding="utf-8"))["samples"] == got
    out = capsys.readouterr().out
    assert "(step 7) | T 0.8 top_k 50 top_p 0.95 | max 100 new tokens | context 48 | seed 1338 | cpu" in out
    assert sample.PROMPTS["thai"][0] + "\u2016" in out
    one = sample.main([str(tmp_path / "ckpt.pt"), "--prompt", "x = 1", "--temperature", "0", "--max-new-tokens", "5"])
    assert [(s["kind"], s["tokens"], s["stop"]) for s in one] == [("prompt", 5, "5 tokens")]
    with pytest.raises(AssertionError, match="--kinds"):
        sample.main([str(tmp_path / "ckpt.pt"), "--kinds", "thai,french"])


def test_inspect_tokenizer_bytes_cuts_and_sources(tmp_path):
    tok, dec = Tokenizer.from_file(TOKJSON), it.byte_decoder()
    assert sorted(dec.values()) == list(range(256))
    vocab = json.load(open(TOKJSON, encoding="utf-8"))["model"]["vocab"]
    for s, i in [(s, i) for s, i in vocab.items() if i >= 10][::97]:  # the byte map agrees with the tokenizer's decoder
        b = bytes(dec[ch] for ch in s)
        assert tok.decode([i]) == b.decode("utf-8", "replace"), (s, i)
    c = it.cut_stats(["อย่".encode(), "าล".encode(), "ืม".encode(), "เ".encode(), "ก".encode(), b"\xe0\xb8", b"\x82"])
    assert (c["thai cuts"], c["mark cut off"], c["leading vowel cut off"], c["inside a character"]) == (5, 1, 1, 1)
    assert [it.kind(x.encode()) for x in (" เป็น", "    ", " the", "7", "):")] + [it.kind(b"\xe0\xb8")] == [
        "thai", "whitespace", "latin", "digits", "symbols", "UTF-8 piece"]

    texts, seg = fake_data_v2(tmp_path)
    out = it.main(["--sources", str(tmp_path), "--json", str(tmp_path / "t.json")])
    one = out["tokenizers"]["tokenizer"]  # no --compare: the --tokenizer, named after its directory
    assert sum(one["vocab_kinds"].values()) == 32768 - 10 and one["multi_digit"] >= 1  # ๒๕: Thai digits merge
    assert list(out["texts"]) == list(one["texts"]) == [*it.SAMPLES, "val_v2 thai", "val_v2 python"]
    for k, t in texts.items():  # each source's own tokens, its <|eos|> left out
        r = one["texts"][f"val_v2 {k}"]
        assert r["tokens"] == len(seg[k]) - 1 and r["bytes_per_token"] == len(t.encode()) / r["tokens"], r
    assert one["texts"]["python"]["kinds"]["whitespace"] >= 5 and {4, 8} <= set(one["space_runs"])
    assert json.load(open(tmp_path / "t.json", encoding="utf-8")) == json.loads(json.dumps(out))


@pytest.mark.slow  # three Python processes that import torch: 10-40 s
def test_sample_notebook_on_a_tiny_checkpoint(tmp_path):
    """Every code cell of notebooks/kaen_sample_kaggle.ipynb: this repo as the clone, a tiny checkpoint and a fake
    kaen-data-v2 as the inputs; the scripts run for real (8 new tokens a sample)."""
    nb = json.load(open(os.path.join(ROOT, "notebooks", "kaen_sample_kaggle.ipynb"), encoding="utf-8"))
    settings, setup, run_cell = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inp, out = tmp_path / "input", tmp_path / "out"
    tiny_ckpt(inp / "kaen-v1-r22-28k" / "checkpoints" / "DEV" / "gpu1" / "ckpt.pt")
    fake_data_v2(inp / "datasets" / "kaen-data-v2")
    out.mkdir()
    paths = f"{ROOT!r}, {out.as_posix()!r}, {inp.as_posix()!r}"
    for old, new in {'"/tmp/Kaen", "/kaggle/working", "/kaggle/input"': paths,
                     'subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)\n': ""}.items():
        assert setup.count(old) == 1, old
        setup = setup.replace(old, new)
    ns = {}
    exec(settings, ns)
    ns["MAX_NEW"] = 8
    exec(setup, ns)
    exec(run_cell, ns)
    assert os.path.normpath(ns["V2_DIR"]) == os.path.normpath(inp / "datasets" / "kaen-data-v2")
    assert list(json.load(open(out / "tokenizer_inspect.json", encoding="utf-8"))["texts"])[-2:] == [
        "val_v2 thai", "val_v2 python"]
    for name, n in (("greedy", 8), ("t0.8", 16)):  # 8 standard prompts, --n 2 for the draws
        got = json.load(open(out / f"samples_{name}.json", encoding="utf-8"))["samples"]
        assert len(got) == n and all(s["tokens"] <= 8 for s in got), (name, got)
