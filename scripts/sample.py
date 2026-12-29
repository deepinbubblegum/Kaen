"""Sample text from a Kaen checkpoint, on the CPU by default: KV-cached decoding of the main head with temperature,
top-k and top-p. Each prompt starts a new document (after <|eos|>, as in the training stream), and a sample ends at
<|eos|> or after --max-new-tokens; prompt + sample stay within the checkpoint's train.seq_len (the positions it saw).

    python scripts/sample.py ckpt.pt                     # the standard prompts: english, python, thai, thai_web
    python scripts/sample.py ckpt.pt --temperature 0     # greedy
    python scripts/sample.py ckpt.pt --prompt "def add(a, b):" --n 3 --json samples.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaen.models.mtp import MTPLM  # noqa: E402
from kaen.utils.kv_cache import KVCache  # noqa: E402
from train_ar_baseline import strip_prefix  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = {  # one kind per val_v2 source: FineWeb-Edu, codeparrot, Thai Wikipedia, FineWeb-2 Thai (news, chat)
    "english": ["The water cycle describes how water moves between the oceans, the air and the land.",
                "In this lesson, students will learn how to"],
    "python": ['def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
               "import os\n\n\ndef list_python_files(path):\n"],
    "thai": ["กรุงเทพมหานคร เป็นเมืองหลวงของประเทศไทย",
             "ช้างเอเชีย เป็นสัตว์เลี้ยงลูกด้วยนม"],
    "thai_web": ["วันนี้ (28 ธ.ค.) กรมอุตุนิยมวิทยาพยากรณ์อากาศว่า",
                 "สวัสดีค่ะทุกคน วันนี้จะมารีวิวร้านกาแฟ"],
}


def load(path: str, device: torch.device) -> tuple[MTPLM, dict, int | None]:
    """The model (eval mode), its config and the step it was saved at."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MTPLM(**ck["config"]["model"])
    model.load_state_dict(strip_prefix(ck["model"]))
    return model.to(device).eval(), ck["config"], ck.get("step")


def pick(logits: torch.Tensor, temperature: float, top_k: int, top_p: float, gen: torch.Generator) -> int:
    """One token from the logits [V]: argmax at temperature 0, else a draw from the top_k tokens (0 = all) that make
    up top_p of the probability (the most likely token always stays)."""
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits.float() / temperature
    if 0 < top_k < len(logits):
        logits = logits.masked_fill(logits < logits.topk(top_k).values[-1], float("-inf"))
    if top_p < 1:
        p, idx = logits.softmax(-1).sort(descending=True)
        drop = idx[1:][(p.cumsum(0) - p)[1:] >= top_p]  # those whose higher-ranked tokens already make top_p
        logits = logits.index_fill(0, drop, float("-inf"))
    return int(torch.multinomial(logits.softmax(-1), 1, generator=gen))


@torch.inference_mode()
def generate(model: MTPLM, ids: list[int], max_new: int, eos: int, temperature: float = 0.8, top_k: int = 50,
             top_p: float = 0.95, seed: int = 0) -> list[int]:
    """The tokens after `ids` (not `eos`), at most max_new of them."""
    device = next(model.parameters()).device
    gen, cache, out = torch.Generator().manual_seed(seed), KVCache(len(model.layers)), []
    h = model.trunk(torch.tensor([ids], device=device), 0, cache)
    while len(out) < max_new:
        t = pick(model.out_logits(model.norm(h[0, -1])).cpu(), temperature, top_k, top_p, gen)
        if t == eos:
            break
        out.append(t)
        h = model.trunk(torch.tensor([[t]], device=device), len(cache), cache)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--prompt", action="append", help="a prompt of your own (repeatable); default: the standard set")
    ap.add_argument("--kinds", default=",".join(PROMPTS), help="the standard prompts to run (default: all)")
    ap.add_argument("--n", type=int, default=1, help="samples per prompt")
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50, help="0 = no top-k")
    ap.add_argument("--top-p", type=float, default=0.95, help="1 = no top-p")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1338, help="sample i of a run uses seed + i")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json", help="write the samples here")
    args = ap.parse_args(argv)

    model, cfg, step = load(args.ckpt, torch.device(args.device))
    tok, ctx = Tokenizer.from_file(args.tokenizer), cfg["train"]["seq_len"]
    eos = tok.token_to_id("<|eos|>")
    kinds = [k for k in args.kinds.split(",") if k]
    assert args.prompt or set(kinds) <= set(PROMPTS), f"--kinds {kinds}: the standard set has {list(PROMPTS)}"
    jobs = [("prompt", p) for p in args.prompt] if args.prompt else [(k, p) for k in kinds for p in PROMPTS[k]]
    settings = (f"T {args.temperature} top_k {args.top_k} top_p {args.top_p}" if args.temperature > 0 else "greedy")
    print(f"{args.ckpt} (step {step}) | {settings} | "
          f"max {args.max_new_tokens} new tokens | context {ctx} | seed {args.seed} | {args.device}")
    samples = []
    for kind, prompt in jobs:
        ids = [eos] + tok.encode(prompt).ids
        room = min(args.max_new_tokens, ctx - len(ids))
        assert room > 0, f"prompt of {len(ids) - 1} tokens leaves no room in the context of {ctx}"
        for _ in range(args.n):
            seed, t0 = args.seed + len(samples), time.time()
            new = generate(model, ids, room, eos, args.temperature, args.top_k, args.top_p, seed)
            dt = time.time() - t0
            text = tok.decode(new, skip_special_tokens=False)
            full = " (context full)" if room < args.max_new_tokens else ""
            stop = "eos" if len(new) < room else f"{room} tokens{full}"
            speed = len(new) / max(dt, 1e-9)
            print(f"\n=== {kind} | seed {seed} | {len(new)} tokens, stop: {stop} | {speed:.0f} tok/s")
            print(f"{prompt}\u2016{text}")  # \u2016 marks where the sample starts
            samples.append({"kind": kind, "prompt": prompt, "seed": seed, "tokens": len(new), "stop": stop,
                            "text": text})
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"ckpt": args.ckpt, "settings": vars(args), "samples": samples}, f, ensure_ascii=False, indent=1)
    return samples


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Thai on a Windows console
    main()
