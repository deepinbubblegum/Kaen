"""Streaming generation with a trained Kaen Stage 2 checkpoint.

Usage:
    python generate.py --ckpt checkpoints/stage2/ckpt.pt --tokenizer tokenizer --prompt "def fib(n):"
    python generate.py --ckpt checkpoints/stage2/ckpt.pt --tokenizer tokenizer --chat        # interactive chat
    python generate.py ... --show-trajectory   # print per-level codes + Stage 1 coarse-to-fine previews
    python generate.py ... --concept-levels 2  # plan with concept levels 1..2 only, Level 6 fills in the rest
"""
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext

import torch
from transformers import PreTrainedTokenizerFast

from kaen.models import AEConfig, BlockConceptAutoencoder, GenConfig, KaenGenerator, SamplingConfig
from kaen.utils.amp import autocast_dtype


def load_model(path: str, device: torch.device) -> KaenGenerator:
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    stage1 = BlockConceptAutoencoder(AEConfig.from_dict(cfg["stage1"]["model"]))
    model = KaenGenerator(GenConfig.from_dict(cfg["model"]), stage1)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


class StreamPrinter:
    """Prints only newly decoded text; holds back an incomplete UTF-8 sequence at the end."""

    def __init__(self, tokenizer):
        self.tok, self.ids, self.printed = tokenizer, [], 0

    def push(self, ids: list[int]) -> None:
        self.ids += ids
        text = self.tok.decode(self.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        stable = text.rstrip("\ufffd")
        sys.stdout.write(stable[self.printed:])
        sys.stdout.flush()
        self.printed = len(stable)


def show_trajectory(model: KaenGenerator, tokenizer, block: dict, n_block: int) -> None:
    print(f"\n--- block {n_block} trajectory ---", file=sys.stderr)
    for k, idx in enumerate(block["indices"]):
        preview_ids = model.stage1.decode_from_indices(block["indices"][: k + 1]).argmax(-1)[0].tolist()
        preview = tokenizer.decode(preview_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        codes = idx[0].tolist()
        print(f"  L{k + 1} ({len(codes):2d} codes) {codes if len(codes) <= 8 else str(codes[:8])[:-1] + ', ...]'}"
              f"  -> {preview!r}", file=sys.stderr)
    final = tokenizer.decode(block["tokens"][0].tolist(), skip_special_tokens=False,
                             clean_up_tokenization_spaces=False)
    print(f"  L6 (tokens)  -> {final!r}", file=sys.stderr)


def run(model, tokenizer, prompt: str, args, device, amp) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not ids:
        ids = [tokenizer.bos_token_id]
    prompt_ids = torch.tensor([ids], device=device)
    sampling = SamplingConfig(args.temperature, args.top_p, args.repetition_penalty,
                              args.concept_temperature, args.concept_top_k)
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|end|>")} if args.chat \
        else {tokenizer.eos_token_id}
    printer = StreamPrinter(tokenizer)
    with amp():
        for n, block in enumerate(model.generate(prompt_ids, args.max_new_blocks, tokenizer.eos_token_id, sampling,
                                                 args.concept_levels)):
            toks = block["tokens"][0].tolist()
            if args.chat and (cut := next((i for i, t in enumerate(toks) if t in stop_ids), None)) is not None:
                toks, block["eos"] = toks[:cut], True  # <|end|> also ends a chat turn
            if args.show_trajectory:
                show_trajectory(model, tokenizer, block, n)
            printer.push(toks)
            if block["eos"]:
                break
    print()
    return tokenizer.decode(printer.ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True, help="tokenizer dir from scripts/train_tokenizer.py")
    ap.add_argument("--prompt", help="single prompt; omit for interactive mode")
    ap.add_argument("--chat", action="store_true", help="wrap input in <|user|>..<|end|><|assistant|>")
    ap.add_argument("--system", default=None, help="system prompt for --chat")
    ap.add_argument("--max-new-blocks", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--concept-temperature", type=float, default=1.0)
    ap.add_argument("--concept-top-k", type=int, default=0)
    ap.add_argument("--concept-levels", type=int, default=None,
                    help="concept levels decoded per block before the tokens, 0..K (default: all K; 0 = clean history only; "
                         "k < K needs a checkpoint trained with train.concept_dropout_probs)")
    ap.add_argument("--show-trajectory", action="store_true", help="print per-level codes/previews to stderr")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Thai output on Windows consoles
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dtype = autocast_dtype("auto", device)  # bf16 where native (Ampere+), fp16 on T4 / Turing
    amp = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if amp_dtype else nullcontext
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    model = load_model(args.ckpt, device)

    history = f"<|system|>{args.system}<|end|>" if args.chat and args.system else ""
    prompts = [args.prompt] if args.prompt is not None else None
    while True:
        if prompts is not None:
            if not prompts:
                break
            user = prompts.pop()
        else:
            try:
                user = input("\n>>> ")
            except (EOFError, KeyboardInterrupt):
                break
        if args.chat:
            history += f"<|user|>{user}<|end|><|assistant|>"
            reply = run(model, tokenizer, history, args, device, amp)
            history += reply + "<|end|>"  # multi-turn context
        else:
            sys.stdout.write(user)
            run(model, tokenizer, user, args, device, amp)


if __name__ == "__main__":
    main()
