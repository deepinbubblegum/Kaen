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
    """Samples aligned `block_size` blocks from a flat uint16 token stream (or synthetic data)."""

    def __init__(self, cfg: dict, block_size: int, vocab_size: int, split: str, device: torch.device,
                 seed: int, start_step: int = 0):
        self.block_size, self.device = block_size, device
        # Offset the sampling stream on resume so batches are not replayed from step 0.
        self.gen = torch.Generator().manual_seed(seed + 2 * start_step + (split == "val"))
        if cfg.get("synthetic"):
            # Repeating motifs give learnable structure; pad id 0 is never generated.
            n_blocks = 4096
            motifs = torch.randint(1, vocab_size, (64, block_size), generator=torch.Generator().manual_seed(seed))
            pick = torch.randint(0, 64, (n_blocks,), generator=self.gen)
            self.blocks = motifs[pick]
            return
        path = cfg["val_bin"] if split == "val" and cfg.get("val_bin") else cfg["train_bin"]
        n_tokens = os.path.getsize(path) // 2
        # Stored as int16 (uint16 has limited op support); reinterpreted as unsigned in batch().
        stream = torch.from_file(path, shared=False, size=n_tokens, dtype=torch.int16)
        blocks = stream[: (n_tokens // block_size) * block_size].view(-1, block_size)
        if not cfg.get("val_bin"):  # hold out the last 1% of blocks
            n_val = max(1, len(blocks) // 100)
            blocks = blocks[-n_val:] if split == "val" else blocks[:-n_val]
        self.blocks = blocks
        print(f"[data] {split}: {len(self.blocks):,} blocks from {path}")

    def batch(self, batch_size: int) -> torch.Tensor:
        idx = torch.randint(0, len(self.blocks), (batch_size,), generator=self.gen)
        x = self.blocks[idx].to(torch.long) & 0xFFFF
        return x.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda" else x


# ----------------------------------------------------------------------------- optim

def make_optimizer(model: torch.nn.Module, tc: dict) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for p in model.parameters():  # parameters() dedups tied weights
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(groups, lr=tc["lr"], betas=tuple(tc["betas"]), fused=fused)


def lr_lambda(tc: dict):
    warmup, total, floor = tc["warmup_steps"], tc["max_steps"], tc["min_lr"] / tc["lr"]

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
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

def save_checkpoint(path: str, model, opt, sched, step: int, cfg: dict):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "step": step, "config": cfg}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the previous checkpoint


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage1_fsq.yaml")
    ap.add_argument("--resume", action="store_true", help="resume from <out_dir>/ckpt.pt if present")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config, e.g. train.lr=3e-4")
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
