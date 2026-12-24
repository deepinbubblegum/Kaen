"""Draft quality of MTP checkpoints on the same real text, so each model's own generated text (and its
repetitiveness) is out of the comparison. Per val row kind (thai / latin / code, as bench_mtp_decode.kind_of):

1. teacher-forced, every val row: accuracy of each head, and agreement argmax(MTP_k at i) == argmax(main at i+k)
   (both predict t_{i+k+1}; MTP_k reads real t_<=i+k through its chain, main reads the real prefix t_<=i+k);
2. chained acceptance from real contexts x_<=n (--positions per row): one speculative_greedy step, i.e. main
   picks t_{n+1}, MTP1 drafts t_{n+2} from that pick, MTP2 drafts t_{n+3} from MTP1's draft, one main forward
   verifies. tokens/forward = 1 + drafts accepted; k=1 is the same step cut after draft 1 (min(accepted, 1)),
   since draft 1 and its check do not depend on later modules. With --rep-penalty values (1.3 = the bench's);
3. main's mean entropy (nats) and mean top-1 probability, teacher-forced.

fp32 throughout, like bench_mtp_decode.py.

    python scripts/draft_agreement.py checkpoints/mtp_d2_f05/ckpt.pt checkpoints/mtp_d2_f05_wsd/ckpt.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import torch
from transformers import PreTrainedTokenizerFast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_mtp_decode import kind_of  # noqa: E402
from kaen.models.mtp import MTPLM, speculative_greedy  # noqa: E402
from train_stage1 import BlockData  # noqa: E402

KINDS = ("thai", "latin", "code", "all")


@torch.no_grad()
def teacher_forced(model: MTPLM, rows: torch.Tensor, kinds: list[str], bs: int = 16):
    """-> ({kind: {metric: mean}}, main argmax [R, L], MTP1 argmax [R, L-1]) over every position of every row."""
    sums: dict = defaultdict(lambda: defaultdict(float))
    preds0, preds1 = [], []
    dev = model.lm_head.weight.device
    for s in range(0, len(rows), bs):
        ids = rows[s : s + bs].to(dev)
        T = ids.shape[1] - 1
        h0 = model.trunk(ids[:, :-1])
        logp = torch.log_softmax(model.lm_head(model.norm(h0)).float(), -1)  # [B, T, V]
        main = logp.argmax(-1)  # main[:, i] predicts t_{i+1}
        per_row = {"main acc": (main == ids[:, 1:]).float().sum(1),
                   "main entropy": -(logp.exp() * logp).sum(-1).sum(1),
                   "main top-1 p": logp.max(-1).values.exp().sum(1)}
        del logp
        counts = {"main": T}
        for k, (m, h) in enumerate(zip(model.mtp, model.mtp_hiddens(h0, ids)), 1):
            pk = model.lm_head(m.out_norm(h[:, : T - k])).argmax(-1)  # position i predicts t_{i+k+1}
            per_row[f"mtp{k} acc"] = (pk == ids[:, k + 1 :]).float().sum(1)
            per_row[f"mtp{k} agree"] = (pk == main[:, k:]).float().sum(1)
            counts[f"mtp{k}"] = T - k
            if k == 1:
                preds1.append(pk.cpu())
        preds0.append(main.cpu())
        for name, v in per_row.items():
            n = counts[name.split()[0]]
            for r, kind in enumerate(kinds[s : s + bs]):
                for key in (kind, "all"):
                    sums[key][name] += v[r].item()
                    sums[key]["n " + name] += n
    out = {kind: {name: d[name] / d["n " + name] for name in d if not name.startswith("n ")} for kind, d in sums.items()}
    return out, torch.cat(preds0), torch.cat(preds1)


@torch.no_grad()
def chained(model: MTPLM, rows: torch.Tensor, kinds: list[str], positions: list[int], pen: float, tf=None):
    """{kind: (tokens/fwd k=1, tokens/fwd k=2, P(draft 1 kept), P(draft 2 kept | draft 1 kept), contexts)}.
    tf = (main argmax, MTP1 argmax) from teacher_forced(): with pen 1 checks that decoding picks the same tokens."""
    acc: dict = defaultdict(list)
    same_p = same_d1 = n_d1 = 0
    dev = model.lm_head.weight.device
    for r in range(len(rows)):
        for n in positions:
            _, st = speculative_greedy(model, rows[r : r + 1, : n + 1].to(dev), 2, repetition_penalty=pen)
            a = st["accepted"][0]  # max_new 2: exactly one draft + verify step
            acc[kinds[r]].append(a)
            acc["all"].append(a)
            if tf is not None:
                toks, drafts = st["drafts"][0]
                p, d1 = int(toks[0, -1]), int(drafts[0, 0])
                same_p += p == int(tf[0][r, n])
                if p == int(rows[r, n + 1]):  # main picked the real token: MTP1 saw exactly what it sees in tf
                    n_d1 += 1
                    same_d1 += d1 == int(tf[1][r, n])
    if tf is not None:
        print(f"    self-check (pen 1): decode's first token == teacher-forced main argmax in "
              f"{same_p / len(acc['all']):.2%}; draft 1 == teacher-forced MTP1 argmax in {same_d1 / max(n_d1, 1):.2%} "
              f"of {n_d1} contexts where that token was the real one")
    res = {}
    for kind, a in acc.items():
        a = torch.tensor(a, dtype=torch.float)
        kept1 = (a >= 1).float().mean().item()
        res[kind] = (1 + a.clamp(max=1).mean().item(), 1 + a.mean().item(), kept1,
                     (a >= 2).float().mean().item() / max(kept1, 1e-9), len(a))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--tokenizer", default="tokenizer")
    ap.add_argument("--positions", type=int, nargs="+", default=[31, 95, 159, 223],
                    help="context ends n (0-based) per val row for the chained measurement")
    ap.add_argument("--rep-penalty", type=float, nargs="+", default=[1.0, 1.3])
    ap.add_argument("--rows", type=int, default=0, help="first N val rows only (0 = all)")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    tok = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    rows = kinds = None
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg, tc = ck["config"], ck["config"]["train"]
        model = MTPLM(**{k: v for k, v in cfg["model"].items() if k != "block_size"})
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        assert len(model.mtp) >= 2, "needs MTP depth >= 2"
        model.mtp = model.mtp[:2]  # draft with t+2, t+3 (a D=3 model is compared on its first two modules)
        if rows is None:  # same rows for every checkpoint
            val = BlockData(cfg["data"], tc["seq_len"] + 1, cfg["model"]["vocab_size"], "val", device, tc["seed"])
            rows = val.blocks.to(torch.long) & 0xFFFF
            rows = rows[: args.rows] if args.rows else rows
            kinds = [kind_of(tok.decode(r.tolist())) for r in rows]
            print("[rows] " + " | ".join(f"{k} {kinds.count(k)}" for k in KINDS[:3]) + f" | all {len(rows)}")
        tf, p0, p1 = teacher_forced(model, rows, kinds)
        print(f"\n{path}")
        print(f"  teacher-forced  {'kind':5} | main acc | entropy | top-1 p | t+2 acc | t+2 = main | t+3 acc | t+3 = main")
        for kind in [k for k in KINDS if k in tf]:
            m = tf[kind]
            print(f"  {'':15} {kind:5} | {m['main acc']:8.3f} | {m['main entropy']:7.3f} | {m['main top-1 p']:7.3f} | "
                  f"{m['mtp1 acc']:7.3f} | {m['mtp1 agree']:10.3f} | {m['mtp2 acc']:7.3f} | {m['mtp2 agree']:10.3f}")
        for pen in args.rep_penalty:
            res = chained(model, rows, kinds, args.positions, pen, (p0, p1) if pen == 1.0 else None)
            for kind in [k for k in KINDS if k in res]:
                t1, t2, kept1, kept2, n = res[kind]
                print(f"  chained pen {pen:<3} {kind:5} | tok/fwd k=1 {t1:.3f} | k=2 {t2:.3f} | P(d1 kept) {kept1:.3f} "
                      f"| P(d2 kept | d1 kept) {kept2:.3f} | {n} contexts")


if __name__ == "__main__":
    main()
