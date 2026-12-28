"""scripts/scoreboard.py: one text for every model (its bytes the same in any tokenizer), every token after the
separator predicted once, and the nats of a Kaen checkpoint / a Hugging Face model as their own forward gives them."""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import scoreboard as sb  # noqa: E402
from eval_full_val import text_bytes  # noqa: E402
from inspect_tokenizer import token_lengths  # noqa: E402
from test_mtp import head_logits  # noqa: E402
from test_tokenizer_v2 import DOCS, TOKJSON, fake_v2  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

V = 32768  # tokenizer A's ids


def kaen_ckpt(path, depth=0):
    torch.manual_seed(0)
    model = MTPLM(V, 32, 2, 4, 2, max_seq_len=256, mtp_depth=depth)
    torch.save({"model": model.state_dict(), "step": 10, "config": {
        "model": {"vocab_size": V, "d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 256,
                  "mtp_depth": depth}, "train": {"seq_len": 256, "batch_size": 32}}}, path)
    return model


def hf_dir(path, tie=True):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=V, n_embd=16, n_layer=1, n_head=2, n_positions=2048,
                                  tie_word_embeddings=tie, eos_token_id=2, bos_token_id=1)
    model = transformers.GPT2LMHeadModel(cfg)
    model.save_pretrained(path)
    transformers.PreTrainedTokenizerFast(tokenizer_file=TOKJSON, eos_token="<|eos|>",
                                         bos_token="<|bos|>").save_pretrained(path)
    return model


def test_documents_are_val_v2s_text_and_kaen_a_streams_its_ids(tmp_path):
    seg = fake_v2(tmp_path)["val"]
    docs = sb.documents(str(tmp_path))
    lens = token_lengths(TOKJSON)
    assert {s: sum(len(d.encode()) for d in ds) for s, ds in docs.items()} == text_bytes(
        str(tmp_path / "val_v2.bin"), torch.tensor(lens))  # every byte of the text, none twice
    tok = Tokenizer.from_file(TOKJSON)
    enc = lambda ds: [e.ids for e in tok.encode_batch_fast(ds, add_special_tokens=False)]  # noqa: E731
    for s, ds in docs.items():  # in tokenizer A: the val_v2.bin segment itself, after one separator
        assert sb.stream(enc, ds, 2).tolist() == [2] + seg[s], s
    few = sb.documents(str(tmp_path), max_bytes=60)
    assert all(1 <= len(few[s]) < len(docs[s]) and few[s] == docs[s][: len(few[s])] for s in docs)


def test_stream_nats_predicts_every_token_once_whatever_the_rows():
    ids = torch.arange(1, 1001)
    seen = []

    def nll(rows):  # records each target with its context's first token
        seen.extend((int(r[0]), int(t)) for r in rows for t in r[1:])
        return float(rows[:, 1:].sum())

    for seq_len, batch in ((256, 3), (100, 1), (999, 2), (5000, 1)):
        seen.clear()
        nats, n = sb.stream_nats(nll, ids, seq_len, batch)
        assert n == 999 and nats == float(ids[1:].sum()) and sorted(t for _, t in seen) == ids[1:].tolist()
        assert all(t - c <= seq_len for c, t in seen), seq_len  # no more than seq_len tokens of context


def test_kaen_nats_are_its_main_heads_and_the_compute_leaves_out_mtp_heads(tmp_path):
    model = kaen_ckpt(tmp_path / "ckpt.pt", depth=2).eval()
    nll, enc, sep, total, used, train = sb.kaen_model(str(tmp_path / "ckpt.pt"), TOKJSON, torch.device("cpu"))
    rows = torch.randint(0, V, (3, 257))
    with torch.no_grad():
        ref = F.cross_entropy(head_logits(model, rows[:, :-1])[0].flatten(0, 1), rows[:, 1:].flatten(), reduction="sum")
    assert nll(rows) == pytest.approx(ref.item(), rel=1e-4)
    mtp = sum(p.numel() for n, p in model.named_parameters() if n.startswith("mtp."))
    assert total == sum(p.numel() for p in model.parameters()) and used == total - mtp > 0  # tied: lm_head counted
    assert sep == 2 and train == 10 * 32 * 256


def test_hf_nats_and_compute_params(tmp_path):
    model = hf_dir(tmp_path / "tied").eval()
    nll, enc, sep, total, used, _, tok = sb.hf_model(str(tmp_path / "tied"), torch.device("cpu"))
    ids = torch.randint(0, V, (1, 300))
    with torch.no_grad():
        ref = F.cross_entropy(model(ids[:, :-1]).logits[0], ids[0, 1:], reduction="sum").item()
    assert nll(ids) == pytest.approx(ref, rel=1e-4) and nll.fp32 == 0 and sep == 2
    wpe = model.transformer.wpe.weight.numel()
    assert total == sum(p.numel() for p in model.parameters()) and used == total - wpe  # tied wte = the output head
    untied = hf_dir(tmp_path / "untied", tie=False)
    _, _, _, total, used, _, _ = sb.hf_model(str(tmp_path / "untied"), torch.device("cpu"))
    assert used == total - untied.transformer.wte.weight.numel() - wpe


def test_main_scores_every_model_on_the_same_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # CPU: this machine runs no GPU work
    fake_v2(tmp_path / "data")
    kaen_ckpt(tmp_path / "ckpt.pt")
    hf_dir(tmp_path / "hf")
    monkeypatch.setattr(sys, "argv", ["scoreboard.py", "--data", str(tmp_path / "data"), "--kaen",
                                      f"k={tmp_path / 'ckpt.pt'}", "--hf", f"g={tmp_path / 'hf'}", "--batch", "2",
                                      "--json", str(tmp_path / "out.json")])
    sb.main()
    out = json.load(open(tmp_path / "out.json"))
    assert list(out) == ["k", "g"] and out["k"]["kind"] == "kaen" and out["g"]["fp32_batches"] == 0
    assert out["k"]["tokenizer"] == sb.TOK_A and out["k"]["train_tokens"] == 10 * 32 * 256
    for s in DOCS:  # one text: the same bytes; both tokenize it with A here, so the same tokens too
        a, b = out["k"]["sources"][s], out["g"]["sources"][s]
        assert a["bytes"] == b["bytes"] and a["tokens"] == b["tokens"] and b["not_round_trip"] == 0
        assert a["bpb"] == pytest.approx(a["nats"] / (a["bytes"] * math.log(2)))
    for r in out.values():
        al = r["all"]
        assert al["bytes"] == sum(x["bytes"] for x in r["sources"].values())
        assert al["bpb"] == pytest.approx(sum(x["nats"] for x in r["sources"].values()) / (al["bytes"] * math.log(2)))
        assert r["flops_per_byte"] == pytest.approx(2 * r["compute_params"] * al["tokens"] / al["bytes"])
        assert np.isfinite(al["bpb"]) and al["bpb"] > 0


@pytest.mark.slow  # four Python processes that import torch (and transformers): 30-60 s
def test_scoreboard_notebook_on_fake_inputs(tmp_path, monkeypatch):
    """Every code cell of notebooks/kaen_scoreboard_kaggle.ipynb: this repo as the clone; as inputs kaen-data-v2, a
    re-encode of it (A's ids under a tokenizer.json of its own), round 24's output (gpu1 on the re-encode, its
    results_DEV.json says so), an older output without results_DEV.json and a tiny Hugging Face model."""
    import hashlib
    import shutil
    nb = json.load(open(os.path.join(sb.ROOT, "notebooks", "kaen_scoreboard_kaggle.ipynb"), encoding="utf-8"))
    settings, setup, run, table = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    inp, out = tmp_path / "input", tmp_path / "out"
    fake_v2(inp / "kaen-data-v2")
    d2 = inp / "kaen-data-v2-d2"
    shutil.copytree(inp / "kaen-data-v2", d2)
    shutil.copy(TOKJSON, d2 / "tokenizer.json")
    m = json.load(open(d2 / "manifest.json"))
    m["reencode"] = {"tokenizer_sha256": hashlib.sha256(open(TOKJSON, "rb").read()).hexdigest()}
    json.dump(m, open(d2 / "manifest.json", "w"))
    for lane in ("gpu0", "gpu1"):
        (inp / "r24" / "checkpoints" / "DEV" / lane).mkdir(parents=True)
        kaen_ckpt(inp / "r24" / "checkpoints" / "DEV" / lane / "ckpt.pt")
    json.dump({"data": {"gpu0": "v2", "gpu1": "v2-d2"}}, open(inp / "r24" / "results_DEV.json", "w"))
    (inp / "r22" / "checkpoints" / "DEV" / "gpu1").mkdir(parents=True)
    kaen_ckpt(inp / "r22" / "checkpoints" / "DEV" / "gpu1" / "ckpt.pt")
    hf_dir(tmp_path / "hf")
    out.mkdir()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # no GPU work on this machine ("" unsets it on Windows)
    paths = f"{sb.ROOT!r}, {out.as_posix()!r}, {inp.as_posix()!r}"
    for old, new in {'"/tmp/Kaen", "/kaggle/working", "/kaggle/input"': paths,
                     'subprocess.run(["git", "-C", REPO, "checkout", "-q", GIT_REF], check=True)\n': "",
                     '    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.51"], check=True)':
                     "    pass"}.items():
        assert setup.count(old) == 1, old
        setup = setup.replace(old, new)
    ns = {}
    exec(settings, ns)
    ns.update(HF={"tiny": ((tmp_path / "hf").as_posix(), 1e9)}, BATCH=2)
    exec(setup, ns)
    norm = lambda p: os.path.normpath(p)  # noqa: E731
    assert norm(ns["DATA"]) == norm(inp / "kaen-data-v2")
    assert {k: norm(t) for k, (_, t) in ns["KAEN"].items()} == {
        "r22/gpu1": norm(sb.TOK_A), "r24/gpu0": norm(sb.TOK_A), "r24/gpu1": norm(d2 / "tokenizer.json")}
    exec(run, ns)
    assert not ns["FAILED"], ns["FAILED"]
    exec(table, ns)
    board = json.load(open(out / "scoreboard.json"))
    assert set(board["results"]) == {"r22/gpu1", "r24/gpu0", "r24/gpu1", "tiny"} and not board["failed"]
    r = board["results"]
    assert r["tiny"]["seq_len"] == 1024 and r["r24/gpu0"]["seq_len"] == 256
    assert board["train_tokens"] == {"r22/gpu1": 10 * 32 * 256, "r24/gpu0": 10 * 32 * 256, "r24/gpu1": 10 * 32 * 256,
                                     "tiny": 1e9}
    assert board["train_flops"]["tiny"] == 6 * r["tiny"]["compute_params"] * 1e9
    assert len({json.dumps({s: x["bytes"] for s, x in v["sources"].items()}) for v in r.values()}) == 1  # one text
    assert r["r24/gpu0"]["all"]["bpb"] == pytest.approx(r["r24/gpu1"]["all"]["bpb"])  # same weights, same ids here
