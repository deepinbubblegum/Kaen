"""Baselines for Kaen Stage 2's token level, with the same trunk as Kaen-Mini.

model.block_size: null -> AR baseline: plain causal next-token LM (each token sees all tokens before it);
                          model.mtp_depth: D adds DeepSeek-V3 style sequential MTP heads (t+2 .. t+1+D,
                          kaen/models/mtp.py), loss = main + model.mtp_lambda * mean(MTP losses).
model.block_size: b    -> block-parallel LM: Kaen's token level without concepts; all b tokens of a block
                          are predicted at once from the history before the block (b = 1 is AR again).
Same data, tokenizer, width/depth, optimizer and tokens per step as configs/stage2_kaen_mini*.yaml, so the
val loss / acc curve over b is the price of parallel prediction.

Usage:
    python scripts/train_ar_baseline.py --config configs/ar_baseline_mini.yaml
    torchrun --standalone --nproc_per_node=2 scripts/train_ar_baseline.py --config configs/mtp_mini_kaggle_t4x2.yaml --resume
    python scripts/train_ar_baseline.py --config configs/ar_baseline_mini.yaml --set model.block_size=8 train.out_dir=checkpoints/bp_mini_b8
    python scripts/train_ar_baseline.py --config configs/mtp_mini.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models import RMSNorm, TransformerBlock, build_hybrid_mask, build_layout  # noqa: E402
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.utils.amp import autocast_dtype  # noqa: E402
from kaen.utils.shortlist import frequency_shortlist, token_counts  # noqa: E402
from train_stage1 import BlockData, load_config, lr_lambda, make_optimizer, save_checkpoint, strip_prefix  # noqa: E402


ARBaseline = MTPLM  # model.mtp_depth: 0 = plain causal LM; D > 0 adds D chained MTP modules


class BlockParallelLM(nn.Module):
    """Concept-free Kaen token level: clean causal stream + one query slot per token of each block.

    Slot j of block b attends to the clean tokens before block b (incl. the prefix) and to the other slots
    of its block, at RoPE position prefix + b * block_size + j, and predicts token j of block b.
    """

    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, n_kv_heads: int,
                 block_size: int, max_seq_len: int = 1024, tie_weights: bool = True):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.slot_emb = nn.Embedding(block_size, d_model)
        self.layers = nn.ModuleList(TransformerBlock(d_model, n_heads, 0.0, max_seq_len, n_kv_heads)
                                    for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self._masks: dict = {}

    def logits(self, ids: torch.Tensor, prefix_len: int = 0) -> torch.Tensor:
        """ids [B, prefix_len + N * block_size] -> logits [B, N * block_size, V] for the aligned tokens."""
        B, T = ids.shape
        bs = self.block_size
        N = (T - prefix_len) // bs
        assert prefix_len + N * bs == T
        key = (N, prefix_len, str(ids.device))
        if key not in self._masks:
            layout = build_layout(N, [], bs, ids.device, prefix_len)  # no concept levels: slots = tokens
            self._masks[key] = (build_hybrid_mask(layout), layout.position_ids)
        mask, pos = self._masks[key]
        slots = self.slot_emb.weight.repeat(N, 1).expand(B, -1, -1)
        x = torch.cat([self.tok_emb(ids), slots.to(self.tok_emb.weight.dtype)], dim=1)
        for blk in self.layers:
            x = blk(x, attn_mask=mask, position_ids=pos)
        return self.lm_head(self.norm(x[:, T:])).float()

    def forward(self, ids: torch.Tensor, prefix_len: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits(ids, prefix_len)
        target = ids[:, prefix_len:]
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        return loss, (logits.argmax(-1) == target).float().mean()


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


def run_batch(model: nn.Module, data: BlockData, batch_size: int):
    """(loss, acc) on one batch. Block-parallel rows hold one extra block; keep a random 0..b-1 token prefix."""
    ids = data.batch(batch_size)
    if not isinstance(model, BlockParallelLM):
        return model(ids)
    p = int(torch.randint(0, model.block_size, (1,), generator=data.gen))
    return model(ids[:, model.block_size - p :], prefix_len=p)


@torch.no_grad()
def evaluate(model: nn.Module, data: BlockData, tc: dict, amp) -> dict:
    """val/loss, val/acc = main next-token head (comparable across runs); val/mtp{k}_* = MTP head k (t+k+1).

    MTPLM: every val row in file order, so two evals of one model agree (random draws of 640 rows moved one
    model's loss by up to 0.16); under DDP each rank takes every world-th batch and the sums are all-reduced, so
    every rank gets the single-process numbers. Block-parallel LM: tc["eval_batches"] random batches with random
    prefixes (single process only)."""
    model.eval()
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if isinstance(model, BlockParallelLM):
        batches = [None] * tc["eval_batches"]
    else:
        rows, bs = data.blocks.to(torch.long) & 0xFFFF, tc["batch_size"]  # int16 on disk
        batches = [rows[i : i + bs] for i in range(0, len(rows), bs)][dist.get_rank() if world > 1 else 0 :: world]
        assert batches, "fewer val batches than ranks"
    sums: dict = {}
    for ids in batches:
        with amp():
            l, a = run_batch(model, data, tc["batch_size"]) if ids is None else model(ids.to(data.device))
        w = 1 if ids is None else len(ids)  # weight by rows: every row has the same positions per head
        for name, (pl, pa) in (getattr(model, "last", None) or {"main": (l, a)}).items():
            pre = "val/" if name == "main" else f"val/{name}_"
            sums[pre + "loss"] = sums.get(pre + "loss", 0.0) + pl.item() * w
            sums[pre + "acc"] = sums.get(pre + "acc", 0.0) + pa.item() * w
    model.train()
    n = len(batches) if batches[0] is None else sum(len(ids) for ids in batches)
    if world > 1:
        keys = sorted(sums)  # same heads on every rank
        t = torch.tensor([sums[k] for k in keys] + [n], dtype=torch.float64, device=data.device)
        dist.all_reduce(t)
        sums, n = dict(zip(keys, t[:-1].tolist())), t[-1].item()
    return {k: v / n for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/ar_baseline_mini.yaml")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE")
    ap.add_argument("--resume", action="store_true", help="continue from <out_dir>/ckpt.pt if it exists")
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

    bs = mc.pop("block_size", None)
    assert not bs or world == 1, "DDP supports MTPLM only (block_size: null)"
    model = (BlockParallelLM(**mc, block_size=bs) if bs else ARBaseline(**mc)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    depth = mc.get("mtp_depth", 0)
    kind = f"block-parallel LM (block_size {bs})" if bs else f"AR + MTP depth {depth}" if depth else "AR baseline"
    amp_desc = {None: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16 + GradScaler"}[amp_dtype]
    print(f"[model] {kind} {n_params / 1e6:.2f}M params | device={device} x {world} rank(s) | amp={amp_desc}")
    K = mc.get("mtp_vocab", 0) or tc.get("eval_vocab", 0)
    if depth and K:  # the same top-K bench_mtp_decode.py --draft-vocab K drafts from (same train.bin, same function)
        counts = token_counts(cfg["data"]["train_bin"], mc["vocab_size"])
        top = frequency_shortlist(counts, K)
        model.set_shortlist(top.to(device))
        print(f"[mtp] shortlist top {K}: {counts[top].sum() / counts.sum():.1%} of train tokens | "
              + ("MTP head CE on it" if mc.get("mtp_vocab") else "eval only (val/mtp*_sl_*)"))
    if depth and mc.get("mtp_kl_alpha"):
        print(f"[mtp] head loss = {1 - mc['mtp_kl_alpha']:g} CE + {mc['mtp_kl_alpha']:g} KL(main || head), teacher detached")
    opt = make_optimizer(model, tc)
    print(f"[optim] AdamW fused={opt.defaults['fused']} | "
          + " | ".join(f"{'mtp' if g['mtp'] else 'trunk'} wd {g['wd0']}: {len(g['params'])} tensors" for g in opt.param_groups))
    if tc.get("fused_adamw", True) and not opt.defaults["fused"]:
        print("[optim] WARNING: fused AdamW unsupported here (needs every param as a CUDA float tensor); using fused=False")
    # AR-then-MTP: steps 1..mtp_start train the main head only (set_mtp_phase); one recompile at the switch.
    mtp_start = int(tc.get("mtp_start_frac", 0.0) * tc["max_steps"]) if depth else 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tc))
    os.makedirs(tc["out_dir"], exist_ok=True)
    ckpt_path = os.path.join(tc["out_dir"], "ckpt.pt")
    step0, train_time = 0, 0.0  # train_time: training wall-clock so far, eval / saving excluded
    if args.resume and os.path.exists(ckpt_path):  # every rank reads it: each one steps its own optimizer copy
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(strip_prefix(ck["model"]))
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step0, train_time = ck["step"], ck.get("train_time", 0.0)
        print(f"[resume] {ckpt_path} at step {step0}")

    ddp = None  # training forward: the model, its DDP wrapper, or torch.compile of either
    if world > 1:
        unused = bool(mtp_start)  # AR-only phase: MTP params get no gradient, which DDP must be told about
        if unused:
            print("[ddp] mtp_start_frac > 0: find_unused_parameters=True (MTP params idle in the AR-only phase)")
        ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=unused)
    fwd = ddp or model  # evaluate() always runs the bare eager model (no extra compiled graphs, no DDP hooks)
    if tc.get("compile"):
        assert not bs, "train.compile supports MTPLM only (run_batch dispatches on the model class)"
        fwd = torch.compile(fwd, mode=tc.get("compile_mode", "default"))
    # AR: seq_len + 1 tokens per row (seq_len next-token targets). Block-parallel: one extra block for the prefix.
    assert not bs or tc["seq_len"] % bs == 0, "seq_len must be a multiple of block_size"
    row = tc["seq_len"] + (bs or 1)
    train_data = BlockData(cfg["data"], row, mc["vocab_size"], "train", device, tc["seed"], step0)
    train_data.rank, train_data.world = rank, world
    val_data = BlockData(cfg["data"], row, mc["vocab_size"], "val", device, tc["seed"])
    metrics_file = open(os.path.join(tc["out_dir"], "metrics.jsonl") if rank == 0 else os.devnull, "a", encoding="utf-8")
    accum = tc.get("grad_accum", 1)  # per rank: batch_size rows per forward, accum forwards per optimizer step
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
    marks, skipped = {}, 0

    def save(path: str, step: int, weights_only: bool = False):
        if weights_only:  # for eval / decoding only: no optimizer state (about 1/3 of the size), cannot resume
            torch.save({"model": strip_prefix(model.state_dict()), "step": step, "config": cfg,
                        "train_time": train_time}, path)
        else:
            save_checkpoint(path, model, opt, sched, step, cfg, scaler=scaler.state_dict(), train_time=train_time)

    for step in range(first, N + 1):
        if depth:
            set_mtp_phase(model, opt, step > mtp_start)
            if mtp_start and step == mtp_start + 1:
                print(f"[mtp] step {step}: MTP heads on")
        opt.zero_grad(set_to_none=True)
        loss = acc = 0.0
        for i in range(accum):
            if tc.get("compile"):
                torch.compiler.cudagraph_mark_step_begin()  # reduce-overhead: a new step may reuse graph outputs
            with ddp.no_sync() if ddp is not None and i < accum - 1 else nullcontext():  # all-reduce once a step
                with amp():
                    l, a = run_batch(fwd, train_data, tc["batch_size"])
                scaler.scale(l / accum).backward()
            loss, acc = loss + l.detach() / accum, acc + a.detach() / accum
        scaler.unscale_(opt)  # clip the true gradients (no-op without fp16)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += scaler.get_scale() < scale  # fp16 overflow: step skipped, scale halved
        sched.step()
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
            print(f"step {step:6d} | loss {rec['train/loss']:.4f} | acc {rec['train/acc']:.3f}{heads} "
                  f"| gnorm {rec['grad_norm']:.2f} | lr {sched.get_last_lr()[0]:.2e}{amp_s} | {dt:.1f}s{mem}")
            metrics_file.write(json.dumps(rec) + "\n")
        do_eval = step % tc["eval_every"] == 0 or step == N or step in eval_steps | save_steps
        do_save = rank == 0 and save_every and step % save_every == 0 and step < N  # the last save is below
        if do_eval or do_save:
            sync()
            train_time += time.time() - t_train
            if do_eval:
                t_eval = time.time()
                m = evaluate(model, val_data, tc, amp)
                print(f"  eval | loss {m['val/loss']:.4f} | acc {m['val/acc']:.3f} | train time {train_time:.1f}s "
                      f"| eval {time.time() - t_eval:.1f}s")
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
    if W > step0:
        print(f"[time] step {first} (compile + warmup) {marks[first] - t_start:.1f}s | steady {(marks[N] - marks[W]) / (N - W):.3f} "
              f"s/step over steps {W + 1}..{N} | {tok_step * (N - W) / (marks[N] - marks[W]):,.0f} tok/s")
    print(f"[time] training wall-clock (eval excluded) {train_time:.1f}s for steps {first}..{N}")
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
