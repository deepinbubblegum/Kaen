"""Stage 2 training (pre-training or SFT): KaenGenerator on top of a frozen Stage 1 autoencoder.

Usage:
    python scripts/train_stage2.py --config configs/stage2_kaen_100m.yaml
    python scripts/train_stage2.py --config configs/stage2_kaen_100m.yaml --resume
    # SFT: point data.train_bin / data.mask_bin at the SFT streams and init from a pre-trained checkpoint
    python scripts/train_stage2.py --set data.mask_bin=data/sft_mask.bin train.init_from=checkpoints/stage2/ckpt.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models import AEConfig, BlockConceptAutoencoder, GenConfig, KaenGenerator  # noqa: E402
from encode_concepts import stage1_fingerprint  # noqa: E402
from train_stage1 import BlockData, load_config, lr_lambda, make_optimizer, save_checkpoint  # noqa: E402

def level_names(n_concept_levels: int) -> list[str]:
    """["L1", ..., "LK", "L<K+1>tok"]; K = 5 gives the original L1..L5, L6tok."""
    return [f"L{k + 1}" for k in range(n_concept_levels)] + [f"L{n_concept_levels + 1}tok"]


def load_stage1(s1cfg: dict, device) -> tuple[BlockConceptAutoencoder, dict]:
    path = s1cfg.get("checkpoint")
    if path:
        ckpt = torch.load(path, map_location="cpu")
        model_cfg = ckpt["config"]["model"]
        stage1 = BlockConceptAutoencoder(AEConfig.from_dict(model_cfg))
        stage1.load_state_dict(ckpt["model"])
        print(f"[stage1] loaded {path} (step {ckpt.get('step')})")
    else:
        model_cfg = s1cfg["model"]
        stage1 = BlockConceptAutoencoder(AEConfig.from_dict(model_cfg))
        print("[stage1] WARNING: no checkpoint given, using a RANDOM Stage 1 (smoke tests only)")
    return stage1.to(device), model_cfg


def with_prefix(x: torch.Tensor, mask: torch.Tensor | None, tc: dict, block_size: int, data: BlockData):
    """Data holds one extra block when random_prefix is on; keep its last `p` tokens as clean-only prefix."""
    if not tc.get("random_prefix"):
        return x, mask, 0
    p = int(torch.randint(0, block_size, (1,), generator=data.gen))
    cut = block_size - p
    return x[:, cut:], None if mask is None else mask[:, cut:], p


def attach_concepts(data: BlockData, path: str | None, model: KaenGenerator) -> None:
    """Use precomputed Stage 1 codes (scripts/encode_concepts.py) for this split instead of encoding batches."""
    if not path:
        return
    d = torch.load(path, map_location="cpu")
    fp = stage1_fingerprint(model.stage1)
    if (d["level_schedule"] != list(model.cfg.level_schedule) or d["block_size"] != model.cfg.block_size
            or abs(d["stage1_fingerprint"] - fp) > 1e-9 * max(1.0, abs(fp))):
        raise ValueError(f"{path} was encoded with another Stage 1 ({d['stage1_checkpoint']}, step "
                         f"{d['stage1_step']}); re-run scripts/encode_concepts.py with this Stage 1")
    n_needed = (data.row_offset + len(data.blocks)) * (data.block_size // model.cfg.block_size)
    assert len(d["codes"]) >= n_needed, f"{path} has {len(d['codes'])} blocks, the token stream needs {n_needed}"
    data.codes = d["codes"]
    print(f"[concepts] precomputed codes from {path}")


def get_batch(data: BlockData, tc: dict, model: KaenGenerator):
    """(x, loss_mask, prefix_len, concept_indices); concept_indices is None without precomputed codes."""
    x, mask, rows = data.sample(tc["batch_size"], return_rows=True)
    x, mask, p = with_prefix(x, mask, tc, model.cfg.block_size, data)
    codes = getattr(data, "codes", None)
    if codes is None:
        return x, mask, p, None
    per_row = data.block_size // model.cfg.block_size  # blocks per sampled row (incl. the prefix block)
    first = 1 if tc.get("random_prefix") else 0  # with a prefix, the row's first block is history only
    blk = rows[:, None] * per_row + torch.arange(first, per_row)  # [B, N] block ids in the file
    c = codes[blk.flatten()].to(device=x.device, dtype=torch.long)
    return x, mask, p, list(c.split(model.level_sizes[:-1], dim=1))


def eval_modes(n_concept_levels: int) -> dict:
    """Name -> (concepts, l6_levels, metric prefix), all evaluated on the same batches.

    teacher: Stage 1 codes, all levels (training condition). self@k: Level 6 uses the model's own greedy
    concepts of levels 1..k (generation with --concept-levels k); self@0 = clean history only.
    For self@k with k < K only the L6tok numbers (and concept levels < k) mean anything.
    """
    modes = {"teacher": ("teacher", None, "val")}
    for k in range(n_concept_levels + 1):
        modes[f"self@{k}"] = ("self", k, f"val_self{k}")
    return modes


@torch.no_grad()
def evaluate(model: KaenGenerator, data: BlockData, tc: dict, amp) -> dict:
    model.eval()
    modes = eval_modes(model.n_concept_levels)
    names = level_names(model.n_concept_levels)
    sums = {name: torch.zeros(2, len(names)) for name in modes}
    total = dict.fromkeys(modes, 0.0)
    for _ in range(tc["eval_batches"]):
        x, mask, p, ci = get_batch(data, tc, model)
        for name, (concepts, l6_levels, _) in modes.items():
            with amp():
                out = model(x, loss_mask=mask, prefix_len=p, concepts=concepts, l6_levels=l6_levels,
                            concept_indices=ci)
            total[name] += out.loss.item()
            sums[name][0] += torch.stack(out.level_losses).float().cpu()
            sums[name][1] += torch.stack(out.level_accs).float().cpu()
    model.train()
    n = tc["eval_batches"]
    m = {}
    for name, (_, _, pre) in modes.items():
        m[f"{pre}/loss"] = total[name] / n
        for i, lvl in enumerate(names):
            m[f"{pre}/loss_{lvl}"] = sums[name][0, i].item() / n
            m[f"{pre}/acc_{lvl}"] = sums[name][1, i].item() / n
    return m


def print_eval(m: dict, n_concept_levels: int):
    for name, (_, k, pre) in eval_modes(n_concept_levels).items():
        names = level_names(n_concept_levels)
        shown = names if k is None else names[:k] + names[-1:]  # skip levels the token level doesn't use
        print(f"  eval[{name:7s}] | " + " ".join(
            f"{lvl} {m[f'{pre}/loss_{lvl}']:.2f}/{m[f'{pre}/acc_{lvl}']:.3f}" for lvl in shown))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage2_kaen_100m.yaml")
    ap.add_argument("--resume", action="store_true", help="resume from <out_dir>/ckpt.pt if present")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE", help="override config, e.g. train.lr=3e-4")
    ap.add_argument("--eval-only", action="store_true",
                    help="evaluate a checkpoint (teacher / self / none concepts) on the val data, no training")
    ap.add_argument("--ckpt", help="checkpoint for --eval-only (default: <out_dir>/ckpt.pt)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    eval_ckpt = None
    if args.eval_only:
        path = args.ckpt or os.path.join(cfg["train"]["out_dir"], "ckpt.pt")
        eval_ckpt = torch.load(path, map_location="cpu")
        # Architecture comes from the checkpoint; data/eval settings from --config/--set.
        cfg["model"], cfg["stage1"] = eval_ckpt["config"]["model"], eval_ckpt["config"]["stage1"]
        print(f"[eval-only] {path} (step {eval_ckpt.get('step')})")
    tc = cfg["train"]
    for k in ("lr", "min_lr", "weight_decay", "grad_clip"):
        tc[k] = float(tc[k])
    torch.manual_seed(tc["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = tc["bf16"] and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else nullcontext
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    stage1, s1_model_cfg = load_stage1(cfg["stage1"], device)
    cfg["stage1"]["model"] = s1_model_cfg  # checkpoint is self-describing for generate.py
    # Concept dropout / scheduled sampling are training settings, applied by the model only in train mode.
    gcfg = GenConfig.from_dict({**cfg["model"], "concept_dropout_probs": tc.get("concept_dropout_probs"),
                                "concept_sample_prob": float(tc.get("concept_sample_prob") or 0.0)})
    model = KaenGenerator(gcfg, stage1).to(device)
    print(f"[model] {model.num_params() / 1e6:.2f}M trainable params "
          f"(+{model.num_params(False) / 1e6 - model.num_params() / 1e6:.2f}M frozen Stage 1) "
          f"| device={device} bf16={use_bf16} attn={model.attn_backend}")

    seq_len = gcfg.block_size * (tc["seq_blocks"] + (1 if tc.get("random_prefix") else 0))
    if eval_ckpt is not None:
        model.load_state_dict(eval_ckpt["model"])  # includes the frozen Stage 1 it was trained with
        val_data = BlockData(cfg["data"], seq_len, gcfg.vocab_size, "val", device, tc["seed"])
        attach_concepts(val_data, cfg["data"].get("concepts_val"), model)
        print_eval(evaluate(model, val_data, tc, amp), model.n_concept_levels)
        return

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
    elif tc.get("init_from"):  # e.g. SFT from a pre-trained checkpoint: weights only, fresh optimizer
        model.load_state_dict(torch.load(tc["init_from"], map_location=device)["model"])
        print(f"[init] weights from {tc['init_from']}")

    train_data = BlockData(cfg["data"], seq_len, gcfg.vocab_size, "train", device, tc["seed"], step)
    val_data = BlockData(cfg["data"], seq_len, gcfg.vocab_size, "val", device, tc["seed"])
    attach_concepts(train_data, cfg["data"].get("concepts_train"), model)
    attach_concepts(val_data, cfg["data"].get("concepts_val"), model)
    metrics_file = open(os.path.join(tc["out_dir"], "metrics.jsonl"), "a", encoding="utf-8")

    def log(record: dict):
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()

    accum = tc["grad_accum"]
    names = level_names(model.n_concept_levels)
    print(f"[train] {tc['seq_blocks']} blocks/seq (+random 0..{gcfg.block_size - 1} token prefix: "
          f"{bool(tc.get('random_prefix'))}) | "
          f"~{tc['batch_size'] * accum * gcfg.block_size * tc['seq_blocks']:,} block tokens/step")
    model.train()
    t0 = time.time()
    while step < tc["max_steps"]:
        opt.zero_grad(set_to_none=True)
        lvl_loss = torch.zeros(len(names))
        lvl_acc = torch.zeros(len(names))
        loss_sum = 0.0
        for _ in range(accum):
            x, mask, p, ci = get_batch(train_data, tc, model)
            with amp():
                out = model(x, loss_mask=mask, prefix_len=p, concept_indices=ci)
            (out.loss / accum).backward()
            loss_sum += out.loss.item() / accum
            lvl_loss += torch.stack(out.level_losses).detach().float().cpu() / accum
            lvl_acc += torch.stack(out.level_accs).detach().float().cpu() / accum
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], tc["grad_clip"])
        opt.step()
        sched.step()
        step += 1

        if step % tc["log_every"] == 0 or step == 1:
            dt = time.time() - t0
            t0 = time.time()
            rec = {"step": step, "train/loss": loss_sum, "grad_norm": grad_norm.item(), "lr": sched.get_last_lr()[0]}
            for i, name in enumerate(names):
                rec[f"train/loss_{name}"] = lvl_loss[i].item()
                rec[f"train/acc_{name}"] = lvl_acc[i].item()
            print(f"step {step:6d} | loss {loss_sum:.4f} | "
                  + " ".join(f"{n}:{lvl_loss[i]:.2f}/{lvl_acc[i]:.2f}" for i, n in enumerate(names))
                  + f" | gnorm {rec['grad_norm']:.2f} | lr {rec['lr']:.2e} | {dt:.1f}s")
            log(rec)
        if step % tc["eval_every"] == 0 or step == tc["max_steps"]:
            m = evaluate(model, val_data, tc, amp)
            print_eval(m, model.n_concept_levels)
            log({"step": step, **m})
        if step % tc["save_every"] == 0 or step == tc["max_steps"]:
            save_checkpoint(ckpt_path, model, opt, sched, step, cfg)
            print(f"  saved {ckpt_path}")
    metrics_file.close()


if __name__ == "__main__":
    main()
