"""Download a small, balanced Thai / English / Python starter corpus (Hugging Face `datasets`, streaming).

Writes <out>/train_<source>.txt and <out>/val_<source>.txt. Documents are separated by "<|eos|>",
which the Kaen tokenizer encodes as its EOS special token.

Usage:
    python scripts/prepare_data.py --out data/raw                       # ~60 MB per source (180 MB total)
    python scripts/prepare_data.py --out data/raw --thai-mb 100 --english-mb 50 --python-mb 50
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
import unicodedata

from datasets import load_dataset

# name -> (HF dataset, config, text field). Edit here to swap sources.
SOURCES = {
    "thai": ("wikimedia/wikipedia", "20231101.th", "text"),
    "english": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    "python": ("codeparrot/codeparrot-clean-valid", None, "content"),
}
DOC_SEP = "<|eos|>"


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return text.replace(DOC_SEP, "").strip()  # a literal separator inside a doc would fake a boundary


def write_source(name: str, budget_bytes: int, args) -> None:
    repo, config, field = SOURCES[name]
    ds = load_dataset(repo, config, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    rng = random.Random(f"{args.seed}-{name}")
    seen: set[bytes] = set()
    stats = {"docs": 0, "short": 0, "long": 0, "dup": 0}
    written = 0
    t0 = time.time()
    paths = {split: os.path.join(args.out, f"{split}_{name}.txt") for split in ("train", "val")}
    with open(paths["train"], "w", encoding="utf-8", newline="") as ftrain, \
            open(paths["val"], "w", encoding="utf-8", newline="") as fval:
        for ex in ds:
            text = clean(ex[field] or "")
            if len(text) < args.min_chars:
                stats["short"] += 1
                continue
            if len(text) > args.max_doc_chars:  # e.g. minified / generated code
                stats["long"] += 1
                continue
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            if digest in seen:
                stats["dup"] += 1
                continue
            seen.add(digest)
            doc = text + DOC_SEP + "\n"
            (fval if rng.random() < args.val_frac else ftrain).write(doc)
            written += len(doc.encode("utf-8"))
            stats["docs"] += 1
            if stats["docs"] % 2000 == 0:
                print(f"  [{name}] {written / 1e6:7.1f} / {budget_bytes / 1e6:.0f} MB  {stats['docs']:,} docs  "
                      f"{time.time() - t0:.0f}s", flush=True)
            if written >= budget_bytes:
                break
    print(f"[{name}] done: {written / 1e6:.1f} MB, {stats} -> {paths['train']}, {paths['val']}")
    if written < budget_bytes:
        print(f"[{name}] WARNING: source exhausted before reaching the {budget_bytes / 1e6:.0f} MB budget")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--thai-mb", type=float, default=60)
    ap.add_argument("--english-mb", type=float, default=60)
    ap.add_argument("--python-mb", type=float, default=60)
    ap.add_argument("--val-frac", type=float, default=0.01, help="fraction of documents sent to val")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--max-doc-chars", type=int, default=100_000)
    ap.add_argument("--shuffle-buffer", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    budgets = {"thai": args.thai_mb, "english": args.english_mb, "python": args.python_mb}
    for name, mb in budgets.items():
        if mb > 0:
            write_source(name, int(mb * 1e6), args)


if __name__ == "__main__":
    main()
