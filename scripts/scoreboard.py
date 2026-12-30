"""Bits per byte of any causal LM (a Kaen checkpoint or a Hugging Face model) on one text: the documents of a
kaen-data-v2 directory's val_v2.bin, decoded with the tokenizer its ids are in, or of a JSONL file (fresh_text.py:
articles written after every model's training data), encoded by each model's own tokenizer. Each source's stream starts with the model's separator token and is cut into rows of seq_len + 1 tokens
that overlap by one, so every token after the separator is predicted once and every byte of the text is counted
once: the bytes are the same for every model, and BPB = nats / (bytes x ln 2) compares tokenizers, sizes and
training budgets. Also the compute: forward FLOPs per byte = 2 x the parameters a token's forward pass multiplies by
(input embeddings and the MTP heads left out; a tied output head counted) x tokens per byte, attention scores left out.

    python scripts/scoreboard.py --data /kaggle/input/kaen-data-v2 --kaen r22=checkpoints/DEV/gpu1/ckpt.pt \\
        --hf pythia-70m=EleutherAI/pythia-70m --json scoreboard.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models.blocks import MoE  # noqa: E402
from train_ar_baseline import build_model, source_rows, strip_prefix  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK_A = os.path.join(ROOT, "tokenizer", "tokenizer.json")


def documents(data: str, max_bytes: int = 0) -> dict[str, list[str]]:
    """{source: its documents}: of a JSONL file ({"source", "text"} a line, e.g. fresh_text.py's), or the text
    between the <|eos|>s of a kaen-data-v2 directory's val_v2.bin, decoded with the tokenizer its ids are in (a
    re-encoded dataset's own tokenizer.json, else tokenizer A); max_bytes: only each source's first documents up to
    that many UTF-8 bytes (0: all)."""
    out = {}
    if data.endswith(".jsonl"):
        with open(data, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.setdefault(r["source"], []).append(r["text"])
    else:
        with open(os.path.join(data, "manifest.json")) as f:
            m = json.load(f)
        tok = Tokenizer.from_file(os.path.join(data, "tokenizer.json") if m.get("reencode") else TOK_A)
        eos = tok.token_to_id("<|eos|>")
        for s, seg in source_rows(os.path.join(data, "val_v2.bin"), 1).items():
            ids = (seg.reshape(-1).to(torch.long) & 0xFFFF).numpy()
            assert len(ids) and ids[-1] == eos, f"{s}: its val_v2.bin segment does not end in <|eos|>"
            cuts = [-1, *np.flatnonzero(ids == eos).tolist()]
            out[s] = tok.decode_batch([ids[a + 1 : b].tolist() for a, b in zip(cuts, cuts[1:])],
                                      skip_special_tokens=False)
    if max_bytes:
        for s, docs in out.items():
            n = np.cumsum([len(d.encode()) for d in docs])
            out[s] = docs[: max(1, int(np.searchsorted(n, max_bytes, side="right")))]
    return out


def stream(encode, docs: list[str], sep: int) -> torch.Tensor:
    """[sep] + each piece's ids + [sep]: the val_v2.bin layout (pieces between <|eos|>s), in a model's ids."""
    sep = np.array([sep], dtype=np.int64)
    return torch.from_numpy(np.concatenate([sep, *(x for ids in encode(docs) for x in (np.asarray(ids, np.int64), sep))]))


def stream_nats(nll, ids: torch.Tensor, seq_len: int, batch: int) -> tuple[float, int]:
    """Sum over ids[1:] of -ln p(token | the tokens before it in its row), rows of seq_len + 1 tokens starting every
    seq_len tokens (the last one shorter); nll(rows) = that sum for a batch of rows. Returns (nats, tokens predicted)."""
    starts = range(0, len(ids) - 1, seq_len)
    full = [s for s in starts if s + seq_len + 1 <= len(ids)]
    nats, n = 0.0, 0
    for i in range(0, len(full), batch):
        rows = torch.stack([ids[s : s + seq_len + 1] for s in full[i : i + batch]])
        nats, n = nats + nll(rows), n + rows[:, 1:].numel()
    for s in (s for s in starts if s + seq_len + 1 > len(ids)):
        nats, n = nats + nll(ids[s:][None]), n + len(ids) - s - 1
    return nats, n


def compute_params(model: torch.nn.Module, out_weight: torch.Tensor, skip: str = "") -> tuple[int, int]:
    """(parameters, those a token's forward pass multiplies by): every parameter but the embedding tables (an output
    head tied to one is counted: a token is multiplied by it), those under the prefix `skip` and the MoE experts a
    token is not routed to."""
    total = sum(p.numel() for p in model.parameters())
    tables = sum(m.weight.numel() for m in model.modules()
                 if isinstance(m, torch.nn.Embedding) and m.weight is not out_weight)
    unused = sum(p.numel() for name, p in model.named_parameters() if skip and name.startswith(skip))
    idle = sum(m.idle_params() for m in model.modules() if isinstance(m, MoE))
    return total, total - tables - unused - idle


def kaen_model(ckpt: str, tok_path: str, device):
    """(nll, encode, separator, parameters, compute parameters, training tokens) of a Kaen checkpoint: the main head
    of its own eval forward (MTPLM, or HierarchicalNCM with model.ncm_chunk > 0: an exact next-token CE too)."""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg, tc = ck["config"], ck["config"]["train"]
    model = build_model(cfg["model"])
    model.load_state_dict(strip_prefix(ck["model"]))
    model.to(device).eval()
    tok = Tokenizer.from_file(tok_path)
    assert tok.get_vocab_size() <= cfg["model"]["vocab_size"], f"{tok_path}: more ids than {ckpt}'s vocabulary"

    @torch.no_grad()
    def nll(rows):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            model(rows.to(device))
        return model.last["main"][0].item() * rows[:, 1:].numel()  # the mean over the rows' targets

    encode = lambda docs: [e.ids for e in tok.encode_batch_fast(docs, add_special_tokens=False)]  # noqa: E731
    vocab = getattr(model, "vocab", None)
    # shortcut: NCM's main blocks run once per chunk (~1/4 of the tokens) but count here as per token (overstates
    # compute, never flatters Kaen); scale them by tokens per chunk if NCM's MFLOP/B ever decides anything
    total, used = compute_params(model, model.lm_head.weight if vocab is None else None, skip="mtp.")
    if vocab is not None:  # AdaptiveVocab: its tables are the tied output head, put back what was taken off
        # shortcut: counts every cluster's table though a token multiplies by the head's and at most one tail's
        # (overstates compute, never flatters Kaen); weight each tail by its token share if it ever matters
        used += sum(t.weight.numel() for t in vocab.tables)
    # shortcut: training tokens = steps x batch_size x grad_accum x seq_len, a single-process run (DEV 2lane); a ddp
    # run's batch_size is per rank: x world, which the checkpoint does not record
    return (nll, encode, tok.token_to_id("<|eos|>"), total, used,
            ck["step"] * tc["batch_size"] * tc.get("grad_accum", 1) * tc["seq_len"])


def hf_model(name: str, device):
    """The same for a Hugging Face causal LM: fp32 weights, fp16 autocast on CUDA, a batch redone in fp32 if its
    loss is not finite (fp16 overflow). nll.fp32 counts those batches."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(name).float().to(device).eval()
    tok = AutoTokenizer.from_pretrained(name)
    sep = tok.eos_token_id if tok.eos_token_id is not None else tok.bos_token_id
    assert sep is not None, f"{name}: no eos or bos token to separate the documents"

    @torch.no_grad()
    def nll(rows):
        x, y = rows[:, :-1].to(device), rows[:, 1:].to(device)
        for fp16 in (device.type == "cuda", False):
            with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                logits = model(input_ids=x).logits
            s = sum(F.cross_entropy(lg.float(), t, reduction="sum").item() for lg, t in zip(logits, y))  # a row
            # at a time in fp32: 4 rows x 1024 x a 152k vocabulary would be 2.5 GB
            if math.isfinite(s):
                return s
            nll.fp32 += 1
        raise FloatingPointError(f"{name}: a batch's loss is not finite in fp32 either")

    nll.fp32 = 0
    encode = lambda docs: tok(docs, add_special_tokens=False)["input_ids"]  # noqa: E731
    total, used = compute_params(model, model.get_output_embeddings().weight)
    return nll, encode, sep, total, used, None, tok


def evaluate(label, kind, nll, encode, sep, docs, seq_len, batch, total, used, train_tokens, decode=None) -> dict:
    t0, by = time.perf_counter(), {}
    for s, ds in docs.items():
        ids = stream(encode, ds, sep)
        nats, n = stream_nats(nll, ids, seq_len, batch)
        b = sum(len(d.encode()) for d in ds)
        by[s] = {"docs": len(ds), "bytes": b, "tokens": n, "nats": nats, "bpb": nats / (b * math.log(2)),
                 "bytes_per_token": b / n}
        if decode:  # a tokenizer that adds or drops text (a prefix space ...) changes what the model predicts
            by[s]["not_round_trip"] = sum(decode(e) != d for d, e in zip(ds, encode(ds)))
        print(f"{label} | {s}: {n:,} tokens, {b / n:.3f} bytes/token, {by[s]['bpb']:.4f} bits/byte", flush=True)
    b, n, nats = (sum(r[k] for r in by.values()) for k in ("bytes", "tokens", "nats"))
    out = {"kind": kind, "params": total, "compute_params": used, "train_tokens": train_tokens, "seq_len": seq_len,
           "sources": by,
           "all": {"bytes": b, "tokens": n, "nats": nats, "bpb": nats / (b * math.log(2)), "bytes_per_token": b / n},
           "flops_per_byte": 2 * used * n / b, "seconds": round(time.perf_counter() - t0, 1)}
    print(f"{label} | all: {out['all']['bpb']:.4f} bits/byte, {out['flops_per_byte'] / 1e6:.1f} MFLOPs/byte | "
          f"{total / 1e6:.1f}M parameters ({used / 1e6:.1f}M per token) | {out['seconds']:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the text: a kaen-data-v2 directory (or its re-encode) or a .jsonl")
    ap.add_argument("--kaen", nargs="*", default=[], help="LABEL=CKPT[=TOKENIZER] (tokenizer A by default)")
    ap.add_argument("--hf", nargs="*", default=[], help="[LABEL=]MODEL: a Hugging Face id or directory")
    ap.add_argument("--seq-len", type=int, default=256, help="tokens of context at most (Kaen's train.seq_len)")
    ap.add_argument("--hf-seq-len", type=int, help="the same for the --hf models (default: --seq-len)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-bytes", type=int, default=0, help="per source: its first documents up to this (0: all)")
    ap.add_argument("--json", help="write {label: results} here")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    docs, out = documents(args.data, args.max_bytes), {}
    print(f"{args.data}: " + ", ".join(f"{s} {len(d):,} pieces, {sum(len(x.encode()) for x in d):,} bytes"
                                       for s, d in docs.items()) + f" | {device}", flush=True)
    for spec in args.kaen:
        label, ckpt, tok = (spec.split("=") + [TOK_A])[:3]
        nll, encode, sep, total, used, train = kaen_model(ckpt, tok, device)
        out[label] = {**evaluate(label, "kaen", nll, encode, sep, docs, args.seq_len, args.batch, total, used,
                                 train), "ckpt": ckpt, "tokenizer": tok}
    for spec in args.hf:
        label, name = spec.split("=", 1) if "=" in spec else (spec, spec)
        nll, encode, sep, total, used, _, tok = hf_model(name, device)
        out[label] = {**evaluate(label, "hf", nll, encode, sep, docs, args.hf_seq_len or args.seq_len, args.batch,
                                 total, used, None,
                                 lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False)),
                      "model": name, "fp32_batches": nll.fp32}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
