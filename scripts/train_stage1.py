"""Stage 1 training: BlockConceptAutoencoder with multiscale residual FSQ.

Usage:
    python scripts/train_stage1.py --config configs/stage1_fsq.yaml
    python scripts/train_stage1.py --config configs/stage1_fsq.yaml --resume
    python scripts/train_stage1.py --config configs/stage1_fsq.yaml --set data.synthetic=true train.max_steps=200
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
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaen.models import AEConfig, BlockConceptAutoencoder  # noqa: E402


# ----------------------------------------------------------------------------- config

def load_config(path: str, overrides: list[str]) -> dict:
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


# ----------------------------------------------------------------------------- data

class BlockData:
    """Samples aligned `block_size` blocks from a flat uint16 token stream (or synthetic data).

    Optional `mask_bin`: uint8 stream aligned with the tokens (1 = train on token), used for SFT.
    """

    def __init__(self, cfg: dict, block_size: int, vocab_size: int, split: str, device: torch.device,
                 seed: int, start_step: int = 0):
        self.block_size, self.device = block_size, device
        self.masks = None
        self.rank, self.world = 0, 1  # DDP: this process takes slice `rank` of each world x batch_size draw
        self.row_offset = 0  # index of this split's first row in the file (held-out val starts late)
        # Offset the sampling stream on resume so batches are not replayed from step 0.
        self.gen = torch.Generator().manual_seed(seed + 2 * start_step + (split == "val"))
        if cfg.get("synthetic"):
            # Repeating motifs give learnable structure; pad id 0 is never generated.
            n_blocks = 4096
            motifs = torch.randint(1, vocab_size, (64, block_size), generator=torch.Generator().manual_seed(seed))
            pick = torch.randint(0, 64, (n_blocks,), generator=self.gen)
            self.blocks = motifs[pick]
            return
        use_val_file = split == "val" and cfg.get("val_bin")
        path = cfg["val_bin"] if use_val_file else cfg["train_bin"]
        # Stored as int16 (uint16 has limited op support); reinterpreted as unsigned in sample().
        self.blocks = self._load(path, torch.int16, split, hold_out=not cfg.get("val_bin"))
        mask_path = cfg.get("val_mask_bin") if use_val_file else cfg.get("mask_bin")
        if mask_path:
            self.masks = self._load(mask_path, torch.uint8, split, hold_out=not cfg.get("val_bin"))
            assert self.masks.shape == self.blocks.shape, "mask_bin must align with the token stream"
        print(f"[data] {split}: {len(self.blocks):,} blocks from {path}" + (f" (+mask {mask_path})" if mask_path else ""))

    def _load(self, path: str, dtype: torch.dtype, split: str, hold_out: bool) -> torch.Tensor:
        n = os.path.getsize(path) // dtype.itemsize
        stream = torch.from_file(path, shared=False, size=n, dtype=dtype)
        blocks = stream[: (n // self.block_size) * self.block_size].view(-1, self.block_size)
        if hold_out:  # hold out the last 1% of blocks for validation
            n_val = max(1, len(blocks) // 100)
            if split == "val":
                self.row_offset = len(blocks) - n_val
            blocks = blocks[-n_val:] if split == "val" else blocks[:-n_val]
        return blocks

    def _to_device(self, t: torch.Tensor) -> torch.Tensor:
        return t.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda" else t

    def sample(self, batch_size: int, return_rows: bool = False):
        """(x, mask), or (x, mask, rows) with each sample's row index in the file (for precomputed codes)."""
        # every rank draws the same world x batch_size rows and keeps its own slice, so a DDP step trains on
        # exactly the rows one process would draw with batch_size x world (world 1: unchanged)
        idx = torch.randint(0, len(self.blocks), (batch_size * self.world,), generator=self.gen)
        idx = idx[self.rank * batch_size : (self.rank + 1) * batch_size]
        x = self._to_device(self.blocks[idx].to(torch.long) & 0xFFFF)
        mask = None if self.masks is None else self._to_device(self.masks[idx].bool())
        return (x, mask, idx + self.row_offset) if return_rows else (x, mask)

    def batch(self, batch_size: int) -> torch.Tensor:
        return self.sample(batch_size)[0]


# ----------------------------------------------------------------------------- optim

def make_optimizer(model: torch.nn.Module, tc: dict) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only. Params under `mtp.` (MTP heads) get their own groups, marked
    "mtp" with their weight decay kept in "wd0", so AR-then-MTP can hold them still (train_ar_baseline.py)."""
    split: dict = {}
    for name, p in model.named_parameters():  # dedups tied weights
        if p.requires_grad:
            split.setdefault((name.startswith("mtp."), p.dim() >= 2), []).append(p)
    groups = [{"params": split[key], "weight_decay": wd, "wd0": wd, "mtp": key[0]}
              for key, wd in (((False, True), tc["weight_decay"]), ((False, False), 0.0),
                              ((True, True), tc["weight_decay"]), ((True, False), 0.0)) if key in split]
    # fused (one CUDA kernel for all params) needs every param on CUDA as a float; else the plain loop
    params = [p for g in groups for p in g["params"]]
    fused = bool(tc.get("fused_adamw", True)) and all(p.is_cuda and p.is_floating_point() for p in params)
    return torch.optim.AdamW(groups, lr=tc["lr"], betas=tuple(tc["betas"]), fused=fused)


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


# ----------------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(model: BlockConceptAutoencoder, data: BlockData, tc: dict, amp) -> dict:
    """Reconstruction loss/accuracy using levels 1..k for each k (cumulative)."""
    model.eval()
    K = model.bottleneck.num_levels
    sums = {k: [0.0, 0.0] for k in range(1, K + 1)}
    for _ in range(tc["eval_batches"]):
        x = data.batch(tc["batch_size"])
        for k in range(1, K + 1):
            with amp():
                out = model(x, active_levels=k)
            sums[k][0] += out.loss.item()
            sums[k][1] += out.token_acc.item()
    model.train()
    n = tc["eval_batches"]
    metrics = {}
    for k, (loss, acc) in sums.items():
        metrics[f"val/loss_L1-{k}"] = loss / n
        metrics[f"val/acc_L1-{k}"] = acc / n
    return metrics


# ----------------------------------------------------------------------------- checkpoint

def strip_prefix(state: dict) -> dict:
    """State dict without wrapper prefixes (DDP "module.", torch.compile "_orig_mod."): loads into the bare model."""
    out = {}
    for k, v in state.items():
        while k.startswith(("module.", "_orig_mod.")):
            k = k.split(".", 1)[1]
        out[k] = v
    return out


def save_checkpoint(path: str, model, opt, sched, step: int, cfg: dict, **extra):
    tmp = path + ".tmp"
    torch.save({"model": strip_prefix(model.state_dict()), "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(), "step": step, "config": cfg, **extra}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the previous checkpoint


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage1_fsq.yaml")
    ap.add_argument("--resume", action="store_true", help="resume from <out_dir>/ckpt.pt if present")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="override config, e.g. train.lr=3e-4")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    tc = cfg["train"]
    for k in ("lr", "min_lr", "weight_decay", "grad_clip"):
        tc[k] = float(tc[k])  # PyYAML reads "6e-4" as a string
    torch.manual_seed(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = tc["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else nullcontext
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mcfg = AEConfig.from_dict(cfg["model"])
    model = BlockConceptAutoencoder(mcfg).to(device)
    print(f"[model] {model.num_params() / 1e6:.2f}M params | device={device} bf16={use_bf16}")

    opt = make_optimizer(model, tc)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tc))
    os.makedirs(tc["out_dir"], exist_ok=True)
    ckpt_path = os.path.join(tc["out_dir"], "ckpt.pt")
    step = 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        step = ckpt["step"]
        print(f"[resume] from step {step}")

    train_data = BlockData(cfg["data"], mcfg.block_size, mcfg.vocab_size, "train", device, tc["seed"], step)
    val_data = BlockData(cfg["data"], mcfg.block_size, mcfg.vocab_size, "val", device, tc["seed"])
    fwd = torch.compile(model) if tc.get("compile") else model
    metrics_file = open(os.path.join(tc["out_dir"], "metrics.jsonl"), "a", encoding="utf-8")

    def log(record: dict):
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()

    model.train()
    t0 = time.time()
    while step < tc["max_steps"]:
        x = train_data.batch(tc["batch_size"])
        with amp():
            out = fwd(x)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        sched.step()
        step += 1

        if step % tc["log_every"] == 0 or step == 1:
            dt = time.time() - t0
            t0 = time.time()
            rec = {"step": step, "train/loss": out.loss.item(), "train/acc": out.token_acc.item(),
                   "grad_norm": grad_norm.item(), "lr": sched.get_last_lr()[0]}
            print(f"step {step:6d} | loss {rec['train/loss']:.4f} | acc {rec['train/acc']:.3f} "
                  f"| gnorm {rec['grad_norm']:.2f} | lr {rec['lr']:.2e} | {dt:.1f}s")
            log(rec)
        if step % tc["eval_every"] == 0 or step == tc["max_steps"]:
            m = evaluate(model, val_data, tc, amp)
            print("  eval | " + " | ".join(f"L1-{k}: acc {m[f'val/acc_L1-{k}']:.3f}"
                                         for k in range(1, model.bottleneck.num_levels + 1)))
            log({"step": step, **m})
        if step % tc["save_every"] == 0 or step == tc["max_steps"]:
            save_checkpoint(ckpt_path, model, opt, sched, step, cfg)
            print(f"  saved {ckpt_path}")
    metrics_file.close()


if __name__ == "__main__":
    main()
