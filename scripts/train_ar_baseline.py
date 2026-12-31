"""Kaen's trainer: a causal LM (kaen/models/mtp.py MTPLM). model.mtp_depth: D adds DeepSeek-V3 style sequential
MTP heads (t+2 .. t+1+D); loss = main + model.mtp_lambda * mean(MTP losses). mtp_depth 0 = plain AR baseline.
model.ncm_chunk > 0: the hierarchical next-concept model instead (kaen/models/ncm.py, build_model).

Usage:
    python scripts/train_ar_baseline.py --config configs/ar_baseline_mini.yaml
    torchrun --standalone --nproc_per_node=2 scripts/train_ar_baseline.py --config configs/mtp_mini_kaggle_t4x2.yaml --resume
    python scripts/train_ar_baseline.py --config configs/mtp_mini.yaml --set train.max_steps=200 train.out_dir=checkpoints/try
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models.blocks import MoE  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.models.ncm import HierarchicalNCM  # noqa: E402
from kaen.utils.amp import autocast_dtype  # noqa: E402
from kaen.utils.muon import Muon  # noqa: E402
from kaen.utils.shortlist import frequency_shortlist, token_counts  # noqa: E402


def build_model(mc: dict) -> nn.Module:
    """The model of a config's model section: MTPLM, or with model.ncm_chunk > 0 HierarchicalNCM (ncm_enc encoder
    blocks and ncm_dec decoder blocks over tokens, n_layers main blocks over chunks of ~ncm_chunk tokens)."""
    if not mc.get("ncm_chunk"):
        return MTPLM(**mc)
    off = [k for k in ("mtp_depth", "moe_hidden", "moe_dense_first", "adaptive_cutoffs", "scaled_residual_init")
           if mc.get(k)]
    assert not off, f"model.ncm_chunk: set {off} to 0 / null / false (not in HierarchicalNCM)"
    # moe_experts: the decoder blocks' MLPs (encoder and main stay dense)
    return HierarchicalNCM(mc["vocab_size"], mc["d_model"], mc["n_heads"], mc["n_kv_heads"], mc["ncm_enc"],
                           mc["n_layers"], mc["ncm_dec"], mc["ncm_chunk"], max_seq_len=mc["max_seq_len"],
                           qk_norm=mc.get("qk_norm", False), ce_chunk=mc.get("ce_chunk", 2048),
                           value_residual=bool(mc.get("value_residual")), moe_experts=mc.get("moe_experts", 0),
                           moe_top_k=mc.get("moe_top_k", 2))


def load_config(path: str, overrides: list[str]) -> dict:
    """The yaml config with --set KEY=VALUE overrides (values parsed as yaml); unknown keys are an error."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(value)
    return cfg


def source_rows(path: str, row_len: int, key: str = "val_tokens") -> dict:
    """{source: its rows} of a kaen-data-v2 token file (train.bin: key "train_tokens"; val_v2.bin: "val_tokens"): the
    sources encoded one after the other in the train_order of the manifest.json beside it, each sources[name][key]
    tokens long. Each source is cut into rows on its own, so no row runs into the next source. Rows of a lazy mmap."""
    with open(os.path.join(os.path.dirname(path), "manifest.json")) as f:
        m = json.load(f)
    n, sizes = os.path.getsize(path) // 2, [m["sources"][s][key] for s in m["train_order"]]
    assert sum(sizes) == n, f"{path}: {n:,} tokens, its manifest's sources {sum(sizes):,}"
    stream = torch.from_file(path, shared=False, size=n, dtype=torch.int16)  # uint16 ids: & 0xFFFF when read
    return {s: seg[: len(seg) // row_len * row_len].view(-1, row_len)
            for s, seg in zip(m["train_order"], torch.split(stream, sizes))}


class BlockData:
    """Rows of `row_len` tokens cut from a flat uint16 token file (data.train_bin / data.val_bin), or synthetic.

    batch() reads the rows without replacement: each epoch is one shuffled order of every row (seeded by seed and
    the epoch), so a 0.94-epoch run sees 94% of the rows once (random draws with replacement saw 61%). `pos` = rows
    drawn so far over all ranks; resume sets it to the rows of the finished steps. DDP: every rank reads the same
    world x batch_size rows and keeps slice `rank`, so a step trains on the rows one process draws with
    batch_size x world. Eval reads `blocks` in file order.
    """

    def __init__(self, cfg: dict, row_len: int, vocab_size: int, split: str, device: torch.device, seed: int):
        self.device, self.seed = device, seed
        self.rank, self.world, self.pos = 0, 1, 0
        self._epoch, self._order = -1, None
        if cfg.get("synthetic"):  # repeating motifs give learnable structure; pad id 0 is never generated
            motifs = torch.randint(1, vocab_size, (64, row_len), generator=torch.Generator().manual_seed(seed))
            pick = torch.Generator().manual_seed(seed + 1 + (split == "val"))
            self.blocks = motifs[torch.randint(0, 64, (4096,), generator=pick)]
            return
        path = cfg["val_bin"] if split == "val" else cfg["train_bin"]
        pick = cfg.get("train_sources") if split == "train" else None
        if pick:  # some sources of a kaen-data-v2 train.bin, in its manifest's order
            rows = source_rows(path, row_len, "train_tokens")
            assert set(pick) <= set(rows), f"data.train_sources {pick}: {path} holds {list(rows)}"
            segs = [r for s, r in rows.items() if s in pick]
        else:
            n = os.path.getsize(path) // 2
            stream = torch.from_file(path, shared=False, size=n, dtype=torch.int16)  # uint16 ids: & 0xFFFF in batch()
            segs = [stream[: (n // row_len) * row_len].view(-1, row_len)]
        # a copy in RAM, 2 bytes a token: from_file is a lazy mmap, and random rows of kaen-data-v2's 1.2 GB train.bin
        # on /kaggle/input are the suspect of round 22's 0.139 s/step (round 20, 78 MB: 0.119)
        self.blocks = torch.cat(segs)
        print(f"[data] {split}: {len(self.blocks):,} blocks from {path}" + (f" ({', '.join(pick)})" if pick else ""))

    def batch(self, batch_size: int) -> torch.Tensor:
        """The next world x batch_size rows of the epoch order (this rank's slice): ids [batch_size, row_len]."""
        need, N, idx = batch_size * self.world, len(self.blocks), []
        while need:
            epoch, i = divmod(self.pos, N)
            if epoch != self._epoch:
                g = torch.Generator().manual_seed(self.seed * 1000 + epoch)
                self._epoch, self._order = epoch, torch.randperm(N, generator=g)
            take = min(need, N - i)
            idx.append(self._order[i : i + take])
            self.pos, need = self.pos + take, need - take
        idx = torch.cat(idx)[self.rank * batch_size : (self.rank + 1) * batch_size]
        x = self.blocks[idx].to(torch.long) & 0xFFFF
        return x.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda" else x


def make_optimizer(model: torch.nn.Module, tc: dict) -> list[torch.optim.Optimizer]:
    """[AdamW] with weight decay on matrices only; train.optimizer muon: [AdamW, Muon], the 2D weights of the blocks
    (layers.*, mtp.*) on Muon at train.muon_lr (default train.lr), Newton-Schulz in train.muon_ns_dtype (fp16 / bf16
    / fp32; default ns_dtype_for), tok_emb (= the tied lm_head) and the norms still on AdamW. MoE's stacked 3D expert
    weights get train.muon_expert_ns_steps Newton-Schulz steps (default 5; 3 on MoE ~150M: no worse, and their NS is
    most of the optimizer step). Params under `mtp.` (MTP heads) get their own groups, marked "mtp" with their weight decay kept in
    "wd0", so AR-then-MTP can hold them still (set_mtp_phase)."""
    assert tc.get("optimizer", "adamw") in ("adamw", "muon")
    muon = tc.get("optimizer", "adamw") == "muon"
    split: dict = {}
    for name, p in model.named_parameters():  # dedups tied weights
        if p.requires_grad:
            mat = p.dim() >= 2
            on_muon = muon and mat and name.startswith(("layers.", "mtp."))
            split.setdefault((on_muon, name.startswith("mtp."), mat), []).append(p)
    groups = lambda m: [{"params": split[(m, *key)], "weight_decay": wd, "wd0": wd, "mtp": key[0]}  # noqa: E731
                        for key, wd in (((False, True), tc["weight_decay"]), ((False, False), 0.0),
                                        ((True, True), tc["weight_decay"]), ((True, False), 0.0)) if (m, *key) in split]
    # fused (one CUDA kernel for all params) needs every param on CUDA as a float; else the plain loop
    params = [p for g in groups(False) for p in g["params"]]
    fused = bool(tc.get("fused_adamw", True)) and all(p.is_cuda and p.is_floating_point() for p in params)
    opts = [torch.optim.AdamW(groups(False), lr=tc["lr"], betas=tuple(tc["betas"]), fused=fused)]
    if groups(True):
        ns = tc.get("muon_ns_dtype") or None
        assert ns in (None, "fp16", "bf16", "fp32"), f"train.muon_ns_dtype must be fp16, bf16, fp32 or null, got {ns!r}"
        ns = ns and {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[ns]
        steps3 = int(tc.get("muon_expert_ns_steps", 5))  # blocks.MoE's stacked 3D experts: a group of their own
        mgroups = [{**g, "params": ps, **({"ns_steps": steps3} if d == 3 else {})} for g in groups(True)
                   for d in (2, 3) if (ps := [p for p in g["params"] if p.dim() == d])]
        mom = tc.get("muon_momentum_dtype") or None
        assert mom in (None, "bf16"), f"train.muon_momentum_dtype must be bf16 or null, got {mom!r}"
        opts.append(Muon(mgroups, lr=float(tc.get("muon_lr") or tc["lr"]), ns_dtype=ns,
                         momentum_dtype=mom and torch.bfloat16))
    return opts


def optimizer_step(model: nn.Module, opts: list, scheds: list, scaler, grad_clip: float) -> tuple[torch.Tensor, bool]:
    """Unscale every optimizer's grads (fp16), clip their joint norm, step every optimizer, then the scale and the
    schedules (one lr_lambda for all). An inf / NaN grad anywhere skips every optimizer: GradScaler alone skips only
    the one holding it, and Muon would still take a momentum step. Returns (the grad norm before clipping, whether
    fp16 overflow skipped the step)."""
    for o in opts:
        scaler.unscale_(o)  # clip the true gradients (no-op without fp16)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scale = scaler.get_scale()
    if len(opts) > 1 and scaler.is_enabled() and not torch.isfinite(gnorm):
        for o in opts:
            o.zero_grad(set_to_none=True)  # no grads: Muon leaves its params alone, AdamW skips on found_inf anyway
    for o in opts:
        scaler.step(o)
    scaler.update()
    for s in scheds:
        s.step()
    return gnorm, scaler.get_scale() < scale  # overflow: the scale halved


def lr_lambda(tc: dict):
    """LR multiplier: linear warmup, then cosine to min_lr (default), or with tc["schedule"] == "wsd": constant,
    then a linear decay to min_lr over the last tc["decay_frac"] of the steps."""
    warmup, total, floor = tc["warmup_steps"], tc["max_steps"], tc["min_lr"] / tc["lr"]
    wsd = tc.get("schedule", "cosine") == "wsd"
    assert tc.get("schedule", "cosine") in ("cosine", "wsd")
    decay_start = total - round(tc.get("decay_frac", 0.2) * total)

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if wsd:
            return 1.0 - (1 - floor) * min(1.0, max(0, step - decay_start) / max(1, total - decay_start))
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    return f


def strip_prefix(state: dict) -> dict:
    """State dict without wrapper prefixes (DDP "module.", torch.compile "_orig_mod."): loads into the bare model."""
    out = {}
    for k, v in state.items():
        while k.startswith(("module.", "_orig_mod.")):
            k = k.split(".", 1)[1]
        out[k] = v
    return out


def save_checkpoint(path: str, model, opts: list, scheds: list, step: int, cfg: dict, **extra):
    """AdamW's state as "optimizer" / "scheduler" (the AdamW-only layout), Muon's (if any) under "muon"."""
    tmp = path + ".tmp"
    muon = {"muon": {"optimizer": opts[1].state_dict(), "scheduler": scheds[1].state_dict()}} if len(opts) > 1 else {}
    torch.save({"model": strip_prefix(model.state_dict()), "optimizer": opts[0].state_dict(),
                "scheduler": scheds[0].state_dict(), **muon, "step": step, "config": cfg, **extra}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the previous checkpoint


def load_optimizers(ck: dict, opts: list, scheds: list) -> None:
    """save_checkpoint's optimizer and schedule states back into opts / scheds."""
    for o, s, st in zip(opts, scheds, (ck, ck.get("muon"))):
        o.load_state_dict(st["optimizer"])
        s.load_state_dict(st["scheduler"])


def set_mtp_phase(model: nn.Module, opt: torch.optim.Optimizer, active: bool) -> None:
    """AR-then-MTP. Inactive: forward skips the MTP heads, and their param groups get lr 0 and weight decay 0,
    set after the scheduler's update, so they cannot move even under a stray zero grad. Active: the schedule's
    lr (no extra warmup) and the groups' own weight decay."""
    model.mtp_active = active
    for g in opt.param_groups:
        if g.get("mtp"):
            g["weight_decay"] = g["wd0"] if active else 0.0
            if not active:
                g["lr"] = 0.0


def ddp_setup() -> tuple[int, int, int]:
    """(rank, world_size, local_rank). Under torchrun (RANK and WORLD_SIZE > 1 set) joins the process group:
    nccl on CUDA, gloo on CPU, or $KAEN_DDP_BACKEND. Otherwise one process: (0, 1, 0), nothing initialized."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if "RANK" not in os.environ or world == 1:
        return 0, 1, 0
    rank, local = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.device_count():
        torch.cuda.set_device(local % torch.cuda.device_count())  # %: ranks may share a GPU (gloo tests)
    dist.init_process_group(os.environ.get("KAEN_DDP_BACKEND") or ("nccl" if torch.cuda.device_count() else "gloo"))
    return rank, world, local


@torch.no_grad()
def all_reduce_grads(model: nn.Module, world: int, device) -> None:
    """The global batch's mean gradient, in place, once a step. DDP's buckets were a second copy of every grad (4 GB
    at 1B params). A param with a grad on some ranks only (an adaptive cluster with no target here) gets zeros here;
    one with no grad on any rank keeps none (optimizers skip it)."""
    ps = [p for p in model.parameters() if p.requires_grad]
    has = torch.tensor([float(p.grad is not None) for p in ps], device=device)
    dist.all_reduce(has)  # how many ranks have each grad
    grads = []
    for p, n in zip(ps, has.tolist()):
        if n:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
            grads.append(p.grad)
    torch._foreach_div_(grads, world)


@torch.no_grad()
def evaluate(model: nn.Module, data: BlockData, tc: dict, amp) -> dict:
    """val/loss, val/acc = main next-token head (comparable across runs); val/mtp{k}_* = MTP head k (t+k+1).

    Every val row in file order, so two evals of one model agree (random draws of 640 rows moved one model's loss
    by up to 0.16); under DDP each rank takes every world-th batch and the sums are all-reduced, so every rank gets
    the single-process numbers."""
    model.eval()
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rows, bs = data.blocks.to(torch.long) & 0xFFFF, tc["batch_size"]  # int16 on disk
    batches = [rows[i : i + bs] for i in range(0, len(rows), bs)][dist.get_rank() if world > 1 else 0 :: world]
    assert batches, "fewer val batches than ranks"
    sums: dict = {}
    for ids in batches:
        with amp():
            model(ids.to(data.device))
        for name, (pl, pa) in model.last.items():  # weight by rows: every row has the same positions per head
            pre = "val/" if name == "main" else f"val/{name}_"
            sums[pre + "loss"] = sums.get(pre + "loss", 0.0) + pl.item() * len(ids)
            sums[pre + "acc"] = sums.get(pre + "acc", 0.0) + pa.item() * len(ids)
        for name, v in getattr(model, "stats", {}).items():  # HierarchicalNCM: val/tokens_per_chunk
            sums["val/" + name] = sums.get("val/" + name, 0.0) + v.item() * len(ids)
    model.train()
    n = sum(len(ids) for ids in batches)
    if world > 1:
        keys = sorted(sums)  # same heads on every rank
        t = torch.tensor([sums[k] for k in keys] + [n], dtype=torch.float64, device=data.device)
        dist.all_reduce(t)
        sums, n = dict(zip(keys, t[:-1].tolist())), t[-1].item()
    return {k: v / n for k, v in sums.items()}


def load_init(model: MTPLM, path: str, device) -> str:
    """train.init_from: every trunk weight from path's checkpoint, and the MTP heads it has (a shallower MTP run
    warm-starts heads 1..its depth; deeper heads keep their random init). Returns the log line."""
    state = strip_prefix(torch.load(path, map_location=device, weights_only=False)["model"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    head = lambda k: int(k.split(".")[1]) + 1  # noqa: E731  (mtp.0.* = head 1, t+2)
    fresh = sorted({head(k) for k in missing if k.startswith("mtp.")})
    loaded = sorted({head(k) for k in state if k.startswith("mtp.")})
    assert not unexpected and all(k.startswith("mtp.") for k in missing) and not set(fresh) & set(loaded), \
        f"train.init_from {path}: not this model's trunk / heads (missing {missing[:3]}, unexpected {unexpected[:3]})"
    parts = [f"{', '.join(map(str, hs))} {what}" for hs, what in ((loaded, "loaded"), (fresh, "fresh")) if hs]
    return f"[init] {path}: every trunk weight loaded" + (", MTP heads " + ", ".join(parts) if parts else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/ar_baseline_mini.yaml")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true", help="continue from <out_dir>/ckpt.pt if it exists")
    ap.add_argument("--stop-at", type=float, default=0, metavar="UNIX_TIME",
                    help="stop at the first log step past this time, with an eval and a resumable ckpt.pt (a session's end)")
    args = ap.parse_args()

    rank, world, _ = ddp_setup()
    if rank:  # one log: other ranks print nothing (errors still reach stderr)
        sys.stdout = open(os.devnull, "w")
    cfg = load_config(args.config, args.set)
    mc, tc = cfg["model"], cfg["train"]
    for k in ("lr", "min_lr", "weight_decay", "grad_clip"):
        tc[k] = float(tc[k])
    torch.manual_seed(tc["seed"])
    # device_count, not is_available: with CUDA_VISIBLE_DEVICES="" Windows reports CUDA available with 0 devices
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.device_count() else torch.device("cpu")
    amp_name = tc.get("amp_dtype") or ("auto" if tc.get("bf16", True) else "fp32")  # older configs: bf16 true/false
    amp_dtype = autocast_dtype(amp_name, device)
    amp = (lambda: torch.autocast(device.type, dtype=amp_dtype)) if amp_dtype else nullcontext
    # fp16: scale the loss so small gradients survive fp16 backward; steps with inf / NaN gradients are skipped
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype == torch.float16)
    if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        print("[amp] WARNING: bf16 is emulated on this GPU (slow); amp_dtype auto / fp16 uses fp16 + GradScaler")
    torch.backends.cuda.matmul.allow_tf32 = True

    model = build_model(mc).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    depth = mc.get("mtp_depth", 0)
    ckpt_path = os.path.join(tc["out_dir"], "ckpt.pt")
    init = tc.get("init_from") or ""
    if tc.get("freeze_trunk"):  # AR-then-MTP from a trained AR model: its trunk stays as it is, the MTP heads learn
        assert init and depth and not tc.get("mtp_start_frac"), \
            "train.freeze_trunk needs train.init_from, model.mtp_depth > 0 and no train.mtp_start_frac"
        model.freeze_trunk()
    if getattr(model, "vocab", None) is not None and not cfg["data"].get("synthetic"):  # ranks by train.bin's counts (synthetic: by id);
        # init_from / resume then load their own over these
        counts = token_counts(cfg["data"]["train_bin"], mc["vocab_size"])
        model.vocab.set_rank(counts)
        share = [counts[model.vocab.rank.cpu() < c].sum() / counts.sum() for c in model.vocab.bounds[1:]]
        print(f"[vocab] adaptive clusters {model.vocab.bounds} (dims {[t.embedding_dim for t in model.vocab.tables]}):"
              f" cumulative {', '.join(f'{s:.1%}' for s in share)} of train tokens")
    if init and not (args.resume and os.path.exists(ckpt_path)):  # resume: its checkpoint holds every weight
        print(load_init(model, init, device))
    kind = f"AR + MTP depth {depth}" if depth else "AR baseline"
    if mc.get("ncm_chunk"):
        kind = (f"NCM ({mc['ncm_enc']} encoder + {mc['n_layers']} main blocks over chunks of ~{mc['ncm_chunk']} "
                f"tokens + {mc['ncm_dec']} decoder)")
    amp_desc = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16 + GradScaler"}[amp_dtype]
    train_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {kind} {n_params / 1e6:.2f}M params" + (f" ({train_n / 1e6:.2f}M trained: trunk frozen)"
                                                              if train_n < n_params else "")
          + (f", {(n_params - sum(m.idle_params() for m in moes)) / 1e6:.2f}M per token (MoE: "
             f"{moes[0].n_experts} experts, top {moes[0].top_k})" if moes else "")
          + f" | device={device} x {world} rank(s) | amp={amp_desc}")
    K = mc.get("mtp_vocab", 0) or tc.get("eval_vocab", 0)
    assert not (mc.get("mtp_vocab") and tc.get("eval_vocab")) or mc["mtp_vocab"] == tc["eval_vocab"], \
        "model.mtp_vocab and train.eval_vocab differ: the model holds one shortlist (set them equal, or one to 0)"
    if depth and K:  # the same top-K bench_mtp_decode.py --draft-vocab K drafts from (same train.bin, same function)
        counts = token_counts(cfg["data"]["train_bin"], mc["vocab_size"])
        top = frequency_shortlist(counts, K)
        model.set_shortlist(top.to(device))
        print(f"[mtp] shortlist top {K}: {counts[top].sum() / counts.sum():.1%} of train tokens | "
              + ("MTP head CE on it" if mc.get("mtp_vocab") else "eval only (val/mtp*_sl_*)"))
    opts = make_optimizer(model, tc)  # [AdamW] or [AdamW, Muon]
    opt = opts[0]
    groups = lambda o: " | ".join(f"{'mtp' if g['mtp'] else 'trunk'} wd {g['wd0']}: {len(g['params'])} tensors "  # noqa: E731
                                  f"{sum(p.numel() for p in g['params']) / 1e6:.2f}M"
                                  + (f" (3D, {g['ns_steps']} NS steps)" if g["params"][0].dim() == 3 else "")
                                  for g in o.param_groups)
    print(f"[optim] AdamW fused={opt.defaults['fused']} | {groups(opt)}")
    if len(opts) > 1:
        print(f"[optim] Muon lr {opts[1].defaults['lr']:.2e} x 0.2 sqrt(max(rows, cols)), Newton-Schulz in "
              f"{str(opts[1].ns_dtype)[6:]} | {groups(opts[1])}")
    if tc.get("fused_adamw", True) and not opt.defaults["fused"]:
        print("[optim] WARNING: fused AdamW unsupported here (needs every param as a CUDA float tensor); using fused=False")
    # AR-then-MTP: steps 1..mtp_start train the main head only (set_mtp_phase); one recompile at the switch.
    mtp_start = int(tc.get("mtp_start_frac", 0.0) * tc["max_steps"]) if depth else 0
    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda(tc)) for o in opts]  # one schedule for every optimizer
    os.makedirs(tc["out_dir"], exist_ok=True)
    step0, train_time = 0, 0.0  # train_time: training wall-clock so far, eval / saving excluded
    if args.resume and os.path.exists(ckpt_path):  # every rank reads it: each one steps its own optimizer copy
        # on the CPU: loaded onto the GPU, its copy of the weights stayed there beside the model's (4 GB at 1B params)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "optimizer" not in ck or ck["config"]["model"] != mc:  # else: 0 steps or old weights under new settings
            raise SystemExit(f"[resume] {ckpt_path} is weights-only or has another model config: use a new train.out_dir")
        if ("muon" in ck) != (len(opts) > 1):
            raise SystemExit(f"[resume] {ckpt_path} was trained with another train.optimizer: use a new train.out_dir")
        model.load_state_dict(strip_prefix(ck["model"]))
        load_optimizers(ck, opts, scheds)
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step0, train_time = ck["step"], ck.get("train_time", 0.0)
        del ck
        print(f"[resume] {ckpt_path} at step {step0}")

    if world > 1:  # every rank starts from rank 0's weights and buffers
        for t in model.state_dict().values():
            dist.broadcast(t, 0)
    fwd = model  # training forward: the model or torch.compile of it; evaluate() runs the bare eager model
    if tc.get("compile"):
        fwd = torch.compile(fwd, mode=tc.get("compile_mode", "default"))
    accum = tc.get("grad_accum", 1)  # per rank: batch_size rows per forward, accum forwards per optimizer step
    row = tc["seq_len"] + 1  # seq_len next-token targets per row
    train_data = BlockData(cfg["data"], row, mc["vocab_size"], "train", device, tc["seed"])
    train_data.rank, train_data.world = rank, world
    train_data.pos = step0 * tc["batch_size"] * accum * world  # resume: continue the epoch order where it stopped
    val_data = BlockData(cfg["data"], row, mc["vocab_size"], "val", device, tc["seed"])
    metrics_file = open(os.path.join(tc["out_dir"], "metrics.jsonl") if rank == 0 else os.devnull, "a", encoding="utf-8")
    tok_step = tc["batch_size"] * accum * world * tc["seq_len"]
    print(f"[train] {tok_step:,} tokens/step = {tc['batch_size']} rows x {accum} accum x {world} rank(s) "
          f"x {tc['seq_len']} tokens")

    model.train()
    N = tc["max_steps"]
    first, W = step0 + 1, step0 + min(10, (N - step0) // 2)  # steps first..W: warmup; s/step timed over W+1..N
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    t_start = t0 = t_train = time.time()
    eval_steps = set(tc.get("eval_steps") or [])  # extra eval points on top of every eval_every steps
    save_steps = set(tc.get("save_steps") or [])  # extra weights-only ckpt_{step}.pt (taken at an eval, untimed)
    save_every = tc.get("save_every") or 0  # rolling <out_dir>/ckpt.pt for --resume (0 = only at the end)
    marks, skipped, paused = {}, 0, 0.0  # paused: eval / save time inside the timed steps W..N-1

    def save(path: str, step: int, weights_only: bool = False):
        if weights_only:  # for eval / decoding only: no optimizer state (about 1/3 of the size), cannot resume
            torch.save({"model": strip_prefix(model.state_dict()), "step": step, "config": cfg,
                        "train_time": train_time}, path)
        else:
            save_checkpoint(path, model, opts, scheds, step, cfg, scaler=scaler.state_dict(), train_time=train_time)

    for step in range(first, N + 1):
        if depth:
            for o in opts:
                set_mtp_phase(model, o, step > mtp_start)
            if mtp_start and step == mtp_start + 1:
                print(f"[mtp] step {step}: MTP heads on")
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss = acc = 0.0
        for i in range(accum):
            if tc.get("compile"):
                torch.compiler.cudagraph_mark_step_begin()  # reduce-overhead: a new step may reuse graph outputs
            with amp():
                l, a = fwd(train_data.batch(tc["batch_size"]))
            scaler.scale(l / accum).backward()
            loss, acc = loss + l.detach() / accum, acc + a.detach() / accum
        if world > 1:
            all_reduce_grads(model, world, device)
        gnorm, skip = optimizer_step(model, opts, scheds, scaler, tc["grad_clip"])
        for m in moes:  # the global batch's loads: every rank moves its bias the same way
            if world > 1:
                dist.all_reduce(m.load)
            m.update_bias()
        skipped += skip
        if args.stop_at and step < N and step % tc["log_every"] == 0:  # the log line syncs here anyway
            late = torch.tensor([float(time.time() >= args.stop_at)], device=device)
            if world > 1:  # every rank stops at the same step: a rank left alone would hang in its next all-reduce
                dist.all_reduce(late, op=dist.ReduceOp.MAX)
            if late.item():
                N = step  # this step is the run's last: eval, final ckpt.pt and summaries as at max_steps
                print(f"[stop] --stop-at reached at step {step} of {tc['max_steps']}: --resume continues")
        if step in (first, W, N):
            sync()
            marks[step] = time.time()
        if step % tc["log_every"] == 0 or step == first:
            dt, t0 = time.time() - t0, time.time()
            if world > 1:  # mean over the whole global batch, not rank 0's slice
                la = torch.stack([loss, acc]).float()
                dist.all_reduce(la)
                loss, acc = la / world
            rec = {"step": step, "train/loss": loss.item(), "train/acc": acc.item(), "grad_norm": gnorm.item()}
            heads = "".join(f" {n} {l.item():.2f}" for n, (l, _) in getattr(model, "last", {}).items()) \
                if depth else ""
            mem = f" | peak {torch.cuda.max_memory_allocated() / 2**30:.1f}/{torch.cuda.max_memory_reserved() / 2**30:.1f}G" \
                if device.type == "cuda" else ""  # allocated / reserved by PyTorch since start (this rank)
            amp_s = f" | scale {scaler.get_scale():.0f}" if scaler.is_enabled() else ""
            heads += "".join(f" | {n} {v.item():.2f}" for n, v in getattr(model, "stats", {}).items())
            print(f"step {step:6d} | loss {rec['train/loss']:.4f} | acc {rec['train/acc']:.3f}{heads} "
                  f"| gnorm {rec['grad_norm']:.2f} | lr {scheds[0].get_last_lr()[0]:.2e}{amp_s} | {dt:.1f}s{mem}")
            metrics_file.write(json.dumps(rec) + "\n")
        do_eval = step % tc["eval_every"] == 0 or step == N or step in eval_steps | save_steps
        do_save = rank == 0 and save_every and step % save_every == 0 and step < N  # the last save is below
        if do_eval or do_save:
            sync()
            t_pause = time.time()
            train_time += t_pause - t_train
            if do_eval:
                t_eval = time.time()
                m = evaluate(model, val_data, tc, amp)
                print(f"  eval | loss {m['val/loss']:.4f} | acc {m['val/acc']:.3f} | train time {train_time:.1f}s "
                      f"| eval {time.time() - t_eval:.1f}s"
                      + (f" | tokens per chunk {m['val/tokens_per_chunk']:.2f}" if "val/tokens_per_chunk" in m else ""))
                for k in range(1, depth + 1):
                    if f"val/mtp{k}_loss" not in m:  # AR-only phase: MTP heads not run
                        continue
                    sl = f" | top-{K} loss {m[f'val/mtp{k}_sl_loss']:.4f} acc {m[f'val/mtp{k}_sl_acc']:.3f}" \
                        if f"val/mtp{k}_sl_loss" in m else ""
                    print(f"  eval[mtp{k} t+{k + 1}] | loss {m[f'val/mtp{k}_loss']:.4f} | acc {m[f'val/mtp{k}_acc']:.3f}{sl}")
                metrics_file.write(json.dumps({"step": step, "train_time": train_time, **m}) + "\n")
                metrics_file.flush()
            if rank == 0 and step in save_steps:
                save(os.path.join(tc["out_dir"], f"ckpt_{step}.pt"), step, weights_only=True)
            if do_save:
                save(ckpt_path, step)
                print(f"  saved {ckpt_path} (step {step})")
            t_train = time.time()
            if W <= step < N:  # marks[W] is taken before step W's eval, marks[N] before step N's
                paused += t_train - t_pause
        if step == N:  # --stop-at moved N below max_steps
            break
    if step0 < W < N:  # --stop-at may stop before step W
        steady = marks[N] - marks[W] - paused  # eval / save time excluded, as from train_time
        print(f"[time] step {first} (compile + warmup) {marks[first] - t_start:.1f}s | steady {steady / (N - W):.3f} "
              f"s/step over steps {W + 1}..{N} | {tok_step * (N - W) / steady:,.0f} tok/s")
    print(f"[time] training wall-clock (eval excluded) {train_time:.1f}s for steps {first}..{N}")
    stack = model.layers if isinstance(model, MTPLM) else [b for k in ("enc", "main", "dec") for b in model.layers[k]]
    lam = [(l, b.attn.v_lambda.tolist()) for l, b in enumerate(stack) if b.attn.v_lambda is not None]  # NCM: enc, main, dec
    if lam:  # how much each block leans on block 0's values
        print("[value residual] v_lambda (own v / v1) per block: " + " | ".join(f"{l} {a:.3f}/{b:.3f}" for l, (a, b) in lam))
    if moes:  # how hard load balancing had to push: a wide spread = a router that favours some experts
        print("[moe] routing bias max - min per block: " + " | ".join(
            f"{l} {(b.mlp.bias.max() - b.mlp.bias.min()).item():.3f}" for l, b in enumerate(stack)
            if isinstance(b.mlp, MoE)))  # NCM: enc, main, dec; dense blocks (moe_dense_first, NCM's enc) have none
    if scaler.is_enabled():
        print(f"[amp] fp16 GradScaler: {skipped} of {N - step0} steps skipped (inf/NaN gradients), "
              f"final scale {scaler.get_scale():.0f}")
    if device.type == "cuda":  # every rank's peak, allocated / reserved
        peak = torch.zeros(2, world, device=device)
        peak[:, rank] = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]) / 2**30
        if world > 1:
            dist.all_reduce(peak)
        print("[mem] peak per GPU (allocated/reserved): " + ", ".join(f"{a:.2f}/{r:.2f}G" for a, r in peak.T.tolist()))
    if rank == 0:
        save(ckpt_path, N)
    metrics_file.close()
    if world > 1:
        dist.barrier()  # no rank exits while rank 0 is still writing the checkpoint
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
