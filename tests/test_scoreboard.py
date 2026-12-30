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
import fresh_text  # noqa: E402
import scoreboard as sb  # noqa: E402
from eval_full_val import text_bytes  # noqa: E402
from inspect_tokenizer import token_lengths  # noqa: E402
from test_mtp import head_logits  # noqa: E402
from test_tokenizer_v2 import DOCS, TOKJSON, fake_v2  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

V = 32768  # tokenizer A's ids


def kaen_ckpt(path, depth=0, **extra):
    torch.manual_seed(0)
    model = MTPLM(V, 32, 2, 4, 2, max_seq_len=256, mtp_depth=depth, **extra)
    if model.vocab is not None:
        model.vocab.set_rank(torch.randperm(V))  # not the identity: the checkpoint must carry it
    torch.save({"model": model.state_dict(), "step": 10, "config": {
        "model": {"vocab_size": V, "d_model": 32, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 256,
                  "mtp_depth": depth, **extra}, "train": {"seq_len": 256, "batch_size": 32}}}, path)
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


def test_kaen_adaptive_vocab_nats_and_compute_count_every_table(tmp_path):
    model = kaen_ckpt(tmp_path / "ckpt.pt", adaptive_cutoffs=[8, 24]).eval()
    nll, _, _, total, used, _ = sb.kaen_model(str(tmp_path / "ckpt.pt"), TOKJSON, torch.device("cpu"))
    rows = torch.randint(0, V, (3, 257))
    with torch.no_grad():
        lp = model.vocab.log_probs(model.norm(model.trunk(rows[:, :-1])))
    assert nll(rows) == pytest.approx(-lp.gather(-1, rows[:, 1:, None]).sum().item(), rel=1e-4)
    assert used == total == sum(p.numel() for p in model.parameters())  # tied tables: all counted as compute


def test_kaen_ncm_nats_are_its_eval_ce(tmp_path):
    """A HierarchicalNCM checkpoint (model.ncm_chunk > 0, rounds 27-29's NCM lanes) scores as the trainer built it."""
    mc = {"vocab_size": V, "d_model": 32, "n_layers": 1, "n_heads": 4, "n_kv_heads": 2, "max_seq_len": 256,
          "ncm_chunk": 4, "ncm_enc": 1, "ncm_dec": 2, "qk_norm": True, "value_residual": True}
    torch.manual_seed(0)
    model = sb.build_model(mc).eval()
    torch.save({"model": model.state_dict(), "step": 10, "config": {"model": mc, "train": {"seq_len": 256,
                                                                                           "batch_size": 32}}},
               tmp_path / "ckpt.pt")
    nll, _, _, total, used, train = sb.kaen_model(str(tmp_path / "ckpt.pt"), TOKJSON, torch.device("cpu"))
    for rows in (torch.randint(0, V, (3, 257)), torch.randint(0, V, (1, 2))):  # full rows, a stream's last 1 target
        with torch.no_grad():
            ref = model(rows)[0].item() * rows[:, 1:].numel()
        assert nll(rows) == pytest.approx(ref, rel=1e-4) and math.isfinite(ref)
    assert total == sum(p.numel() for p in model.parameters()) and 0 < used <= total and train == 10 * 32 * 256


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
    assert ns["FRESH_SINCE"]  # on by default; here the articles are a file of our own (no network in tests)
    ns.update(HF={"tiny": ((tmp_path / "hf").as_posix(), 1e9)}, BATCH=2, FRESH_SINCE=None)
    exec(setup, ns)
    assert ns["TEXTS"] == {"val_v2": ns["DATA"]}
    fresh = [{"source": "thai_fresh", "text": "บทความใหม่ " * 40}, {"source": "english_fresh", "text": "A new page. " * 40}]
    with open(out / "fresh.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in fresh)
    ns["TEXTS"]["fresh"] = (out / "fresh.jsonl").as_posix()
    norm = lambda p: os.path.normpath(p)  # noqa: E731
    assert norm(ns["DATA"]) == norm(inp / "kaen-data-v2")
    assert {k: norm(t) for k, (_, t) in ns["KAEN"].items()} == {
        "r22/gpu1": norm(sb.TOK_A), "r24/gpu0": norm(sb.TOK_A), "r24/gpu1": norm(d2 / "tokenizer.json")}
    exec(run, ns)
    assert not ns["FAILED"], ns["FAILED"]
    exec(table, ns)
    board = json.load(open(out / "scoreboard.json"))
    assert list(board["results"]) == ["val_v2", "fresh"] and not board["failed"]
    assert all(set(v) == {"r22/gpu1", "r24/gpu0", "r24/gpu1", "tiny"} for v in board["results"].values())
    assert list(board["results"]["fresh"]["tiny"]["sources"]) == ["thai_fresh", "english_fresh"]
    r = board["results"]["val_v2"]
    assert r["tiny"]["seq_len"] == 1024 and r["r24/gpu0"]["seq_len"] == 256
    assert board["train_tokens"] == {"r22/gpu1": 10 * 32 * 256, "r24/gpu0": 10 * 32 * 256, "r24/gpu1": 10 * 32 * 256,
                                     "tiny": 1e9}
    assert board["train_flops"]["tiny"] == 6 * r["tiny"]["compute_params"] * 1e9
    assert len({json.dumps({s: x["bytes"] for s, x in v["sources"].items()}) for v in r.values()}) == 1  # one text
    assert r["r24/gpu0"]["all"]["bpb"] == pytest.approx(r["r24/gpu1"]["all"]["bpb"])  # same weights, same ids here


def test_documents_of_a_jsonl_file(tmp_path):
    rows = [("a", "x" * 50), ("b", "ไทย" * 10), ("a", "y" * 50), ("a", "z" * 50)]
    with open(tmp_path / "t.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"source": s, "text": t, "title": "?"}, ensure_ascii=False) + "\n" for s, t in rows)
    assert sb.documents(str(tmp_path / "t.jsonl")) == {"a": ["x" * 50, "y" * 50, "z" * 50], "b": ["ไทย" * 10]}
    assert sb.documents(str(tmp_path / "t.jsonl"), max_bytes=120) == {"a": ["x" * 50, "y" * 50], "b": ["ไทย" * 10]}


def fake_wiki(pages: dict, per_page: int = 2):
    """A MediaWiki API on pages {pageid: (created, info, text)}: logevents per_page at a time (with continue),
    prop=info for many pageids, extracts for one; records every call."""
    calls = []

    def fetch(lang, params):
        calls.append(dict(params))
        if params.get("list") == "logevents":
            ids = sorted((i for i in pages if pages[i][0] >= params["lestart"][:10]), key=lambda i: pages[i][0])
            k = int(params.get("lecontinue", 0))
            d = {"query": {"logevents": [{"pageid": i, "title": f"t{i}", "timestamp": pages[i][0]}
                                         for i in ids[k : k + per_page]]}}
            return {**d, "continue": {"lecontinue": str(k + per_page), "continue": "-||"}} if k + per_page < len(ids) else d
        ids = [int(i) for i in str(params["pageids"]).split("|")]
        if params["prop"] == "info":
            return {"query": {"pages": [{"pageid": i, **pages[i][1]} for i in ids]}}
        assert len(ids) == 1 and "extracts" in params["prop"]  # whole-article extracts: one page a request
        return {"query": {"pages": [{"pageid": ids[0], **pages[ids[0]][1], "extract": pages[ids[0]][2]}]}}

    return fetch, calls


def test_fresh_text_takes_new_articles_only_and_fetches_no_redirect_or_stub():
    long = "ข้อความ " * 300  # 3,000+ bytes
    pages = {1: ("2026-05-30", {"length": 9000}, long),  # before since
             2: ("2026-06-02", {"length": 9000}, long),
             3: ("2026-06-03", {"length": 9000, "redirect": True}, ""),
             4: ("2026-06-04", {"length": 900}, "สั้น"),  # stub: its wikitext is already under min_bytes
             5: ("2026-06-05", {"missing": True}, ""),
             6: ("2026-06-06", {"length": 2500}, "ย่อ " * 50),  # wikitext long enough, its plain text is not
             7: ("2026-06-07", {"length": 9000}, long + "!"),
             8: ("2026-06-08", {"length": 9000}, long + "?")}
    fetch, calls = fake_wiki(pages)
    out = fresh_text.collect("th", "thai_fresh", "2026-06-01", 10**9, 2000, fetch)
    assert [r["pageid"] for r in out] == [2, 7, 8] and out[1]["text"] == (long + "!").strip()
    assert {r["source"] for r in out} == {"thai_fresh"} and out[0]["created"] == "2026-06-02"
    extracts = [c["pageids"] for c in calls if "extracts" in c.get("prop", "")]
    assert extracts == [2, 6, 7, 8]  # never a redirect, a deleted page or a stub by its wikitext
    fetch, calls = fake_wiki(pages)
    assert [r["pageid"] for r in fresh_text.collect("th", "t", "2026-06-01", 3000, 2000, fetch)] == [2]  # max_bytes
    assert [c["pageids"] for c in calls if "extracts" in c.get("prop", "")] == [2]
