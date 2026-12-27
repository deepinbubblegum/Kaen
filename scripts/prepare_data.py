"""Download a small, balanced Thai / English / Python starter corpus (Hugging Face `datasets`, streaming).

Writes <out>/train_<source>.txt and <out>/val_<source>.txt. Documents are separated by "<|eos|>",
which the Kaen tokenizer encodes as its EOS special token.

Usage:
    python scripts/prepare_data.py --out data/raw                       # ~60 MB per source (180 MB total)
    python scripts/prepare_data.py --out data/raw --thai-mb 100 --english-mb 50 --python-mb 50
    # kaen-data-v2 (notebooks/kaen_data_v2_kaggle.ipynb): bigger budgets, v1's val documents kept out of train
    python scripts/prepare_data.py --out raw --thai-mb 3000 --english-mb 1000 --python-mb 3000 --thai-web-mb 1200 \
        --force-val-bin v1/val.bin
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
    "thai_web": ("HuggingFaceFW/fineweb-2", "tha_Thai", "text"),  # CommonCrawl Thai (35.9M docs), from kaen-data-v2
}
# FineWeb-2 crawls th.wikipedia.org: source "thai" has those articles already, and v1's val holds some of them
SKIP_URL = {"thai_web": "wikipedia.org"}
DOC_SEP = "<|eos|>"


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return text.replace(DOC_SEP, "").strip()  # a literal separator inside a doc would fake a boundary


def digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def bin_doc_digests(bin_path: str, tokenizer_json: str) -> frozenset:
    """Digests of the documents in a uint16 .bin that train_tokenizer.py encoded from this script's files: cut at
    <|eos|>, decode, strip (clean() stripped every document; the empty pieces are the EOS after each file)."""
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    ids = np.fromfile(bin_path, dtype=np.uint16)
    cuts = [-1, *np.flatnonzero(ids == tok.token_to_id(DOC_SEP)).tolist(), len(ids)]
    docs = (tok.decode(ids[a + 1:b].tolist(), skip_special_tokens=False).strip() for a, b in zip(cuts, cuts[1:]))
    return frozenset(digest(d) for d in docs if d)


def write_source(name: str, budget_bytes: int, args, force_val: frozenset = frozenset()) -> dict:
    """Stream source `name` into args.out until budget_bytes. force_val: blake2b digests of documents that may only
    go to val (an earlier build's val set, so they stay out of train even if the stream changed); the rng is drawn for
    every document as without it, so no other document changes split. Returns the stats, MB written, exhausted."""
    repo, config, field = SOURCES[name]
    ds = load_dataset(repo, config, split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    rng = random.Random(f"{args.seed}-{name}")
    seen: set[bytes] = set()
    stats = {"docs": 0, "skip_url": 0, "short": 0, "long": 0, "dup": 0, "force_seen": 0, "forced": 0}
    written = 0
    t0 = time.time()
    paths = {split: os.path.join(args.out, f"{split}_{name}.txt") for split in ("train", "val")}
    with open(paths["train"], "w", encoding="utf-8", newline="") as ftrain, \
            open(paths["val"], "w", encoding="utf-8", newline="") as fval:
        for ex in ds:
            if name in SKIP_URL and SKIP_URL[name] in (ex.get("url") or ""):
                stats["skip_url"] += 1
                continue
            text = clean(ex[field] or "")
            if len(text) < args.min_chars:
                stats["short"] += 1
                continue
            if len(text) > args.max_doc_chars:  # e.g. minified / generated code
                stats["long"] += 1
                continue
            d = digest(text)
            if d in seen:
                stats["dup"] += 1
                continue
            seen.add(d)
            doc = text + DOC_SEP + "\n"
            to_val = rng.random() < args.val_frac
            if d in force_val:
                stats["force_seen"] += 1
                if not to_val:
                    to_val, stats["forced"] = True, stats["forced"] + 1
            (fval if to_val else ftrain).write(doc)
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
    return {**stats, "mb": written / 1e6, "exhausted": written < budget_bytes}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--thai-mb", type=float, default=60)
    ap.add_argument("--english-mb", type=float, default=60)
    ap.add_argument("--python-mb", type=float, default=60)
    ap.add_argument("--thai-web-mb", type=float, default=0)
    ap.add_argument("--val-frac", type=float, default=0.01, help="fraction of documents sent to val")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--max-doc-chars", type=int, default=100_000)
    ap.add_argument("--shuffle-buffer", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--force-val-bin", help="an earlier build's val.bin: its documents may only go to val")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json", help="decodes --force-val-bin")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    force_val = bin_doc_digests(args.force_val_bin, args.tokenizer) if args.force_val_bin else frozenset()
    if args.force_val_bin:
        print(f"{len(force_val):,} documents of {args.force_val_bin} may only go to val")
    budgets = {"thai": args.thai_mb, "english": args.english_mb, "python": args.python_mb, "thai_web": args.thai_web_mb}
    return {name: write_source(name, int(mb * 1e6), args, force_val) for name, mb in budgets.items() if mb > 0}


if __name__ == "__main__":
    main()
