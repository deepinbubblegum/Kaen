"""Train tokenizer_v2 candidates on one sample of kaen-data-v2's own text (CPU; Kaggle: Accelerator None).

The sample: whole documents of train.bin, each drawn with the same probability (seeded), so every source keeps its
share of the bytes; decoded with the tokenizer train.bin was encoded with. Every candidate trains on exactly this
text. D1 adds PyThaiNLP newmm word boundaries (pip install pythainlp) for training only: merges never cross a Thai
word, and the saved tokenizer.json is the plain C1 pre-tokenizer (pure BPE when encoding, no segmenter). D2 is D1's
vocabulary as a Unigram model scored on the same word-separated text (train_tokenizer.unigram_from): Viterbi encoding,
no segmenter either. D3: a BPE seed_ratio x --vocab-size on the word-separated text, pruned down to --vocab-size as a
Unicode Unigram (train_tokenizer.unigram_pruned): whole characters, byte fallback, no segmenter.

    python scripts/tokenizer_candidates.py --data /kaggle/input/kaen-data-v2 --out tokenizers --sample-mb 400
    python scripts/tokenizer_candidates.py --data DIR --out r2 --candidates C1 D1 D2 --reuse r1   # copy C1, D1
    python scripts/tokenizer_candidates.py --data DIR --out r3 --candidates D1 D2 D3 --reuse r2   # round 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspect_tokenizer import THAI_WORDS, newmm, token_lengths  # noqa: E402
from train_tokenizer import WORD_SEP, sanity_check, train, unigram_from, unigram_pruned  # noqa: E402

CANDIDATES = {
    "B": {"pattern": "v1"},                                           # v1's rules, retrained on the v2 mix
    "C1": {"pattern": "c1", "max_space_run": 16},                     # + Thai digits apart, whitespace <= 16
    "C2": {"pattern": "c2", "max_space_run": 16},                     # + " 1": a space joins the digit after it
    "D1": {"pattern": "c1", "max_space_run": 16, "words": "newmm"},   # C1 + no merge across a newmm Thai word
    "D2": {"pattern": "c1", "max_space_run": 16, "words": "newmm", "unigram_of": "D1"},  # D1's vocab, Viterbi
    "D3": {"pattern": "c1", "max_space_run": 16, "words": "newmm", "seed_ratio": 1.5},  # BPE 1.5x, pruned, Unicode
}


def sample_docs(data_dir: str, tokenizer_json: str, mb: float, seed: int) -> dict[str, list[str]]:
    """{source: its sampled documents}, about mb MB of text in all: train.bin cut at <|eos|>, each document kept with
    probability mb / (train.bin's MB), decoded and stripped as prepare_data wrote it."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        m = json.load(f)
    ids = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    tok, lens = Tokenizer.from_file(tokenizer_json), np.array(token_lengths(tokenizer_json), dtype=np.int32)
    total = sum(int(lens[ids[i : i + 50_000_000]].sum()) for i in range(0, len(ids), 50_000_000))
    p, rng, eos, out, off = min(1.0, mb * 1e6 / total), np.random.default_rng(seed), tok.token_to_id("<|eos|>"), {}, 0
    for s in m["train_order"]:
        seg = ids[off : off + m["sources"][s]["train_tokens"]]
        off += len(seg)
        bounds = np.array([-1, *np.flatnonzero(seg == eos), len(seg)])
        keep = np.flatnonzero(rng.random(len(bounds) - 1) < p)
        docs = []
        for i in range(0, len(keep), 4096):
            batch = [seg[bounds[k] + 1 : bounds[k + 1]].tolist() for k in keep[i : i + 4096]]
            docs += [d for d in (t.strip() for t in tok.decode_batch(batch, skip_special_tokens=False)) if d]
        out[s] = docs
    assert off == len(ids), f"manifest train_tokens {off:,} != train.bin {len(ids):,}"
    print(f"sample: p = {p:.4f} of train.bin's {total / 1e6:,.0f} MB, seed {seed}")
    return out


def _separate(docs: list[str], segment=None) -> tuple[list[str], int, float]:
    """docs with WORD_SEP between the words of every run of Thai letters; Thai bytes, CPU seconds."""
    segment, nb, t0 = segment or newmm(), 0, time.process_time()

    def words(m):
        nonlocal nb
        nb += len(m.group().encode())
        return WORD_SEP.join(segment(m.group()))
    return [THAI_WORDS.sub(words, d) for d in docs], nb, time.process_time() - t0


def word_separated(docs: list[str], segment=None, workers: int = 1) -> tuple[list[str], dict]:
    """_separate over docs (workers > 1: a process pool running newmm); returns the docs and the speed."""
    t0, chunks = time.perf_counter(), [docs[i : i + 2000] for i in range(0, len(docs), 2000)]
    if workers > 1:
        with Pool(workers) as pool:
            parts = pool.map(_separate, chunks)
    else:
        parts = [_separate(c, segment) for c in chunks]
    out = [d for p in parts for d in p[0]]
    nb, cpu, wall = sum(p[1] for p in parts), sum(p[2] for p in parts), time.perf_counter() - t0
    speed = {"thai_mb": nb / 1e6, "cpu_s": cpu, "wall_s": wall, "workers": workers,
             "mb_per_s_per_process": nb / 1e6 / max(cpu, 1e-9), "mb_per_s": nb / 1e6 / max(wall, 1e-9)}
    print(f"newmm: {speed['thai_mb']:,.1f} MB of Thai letters, {speed['mb_per_s_per_process']:.2f} MB/s per process, "
          f"{wall:.0f} s on {workers} processes ({speed['mb_per_s']:.2f} MB/s)")
    return out, speed


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a kaen-data-v2 directory (train.bin + manifest.json)")
    ap.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"),
                    help="the tokenizer train.bin was encoded with")
    ap.add_argument("--out", required=True, help="writes <out>/<candidate>/tokenizer.json and <out>/candidates.json")
    ap.add_argument("--candidates", nargs="+", default=list(CANDIDATES), choices=list(CANDIDATES))
    ap.add_argument("--sample-mb", type=float, default=400)
    ap.add_argument("--seed", type=int, default=1338)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="newmm processes")
    ap.add_argument("--reuse", help="a previous --out from the same sample: copy the candidates it has")
    args = ap.parse_args(argv)
    for i, name in enumerate(args.candidates):
        base = CANDIDATES[name].get("unigram_of")
        if base and base not in args.candidates[:i]:
            ap.error(f"{name} is built from {base}: list {base} before it")

    by_source = sample_docs(args.data, args.tokenizer, args.sample_mb, args.seed)
    docs, sha = [d for v in by_source.values() for d in v], hashlib.sha256()
    for d in docs:
        sha.update(d.encode() + b"\0")
    out = {"seed": args.seed, "sample_mb": args.sample_mb, "sha256": sha.hexdigest(), "sample": {}, "candidates": {}}
    for s, v in by_source.items():
        out["sample"][s] = {"docs": len(v), "mb": sum(len(d.encode()) for d in v) / 1e6}
    mb = sum(r["mb"] for r in out["sample"].values())
    print(f"sample text: {mb:,.1f} MB, sha256 {out['sha256'][:12]} | " + ", ".join(
        f"{s} {r['mb']:,.1f} MB ({r['mb'] / mb:.1%}, {r['docs']:,} docs)" for s, r in out["sample"].items()))
    if args.reuse:
        with open(os.path.join(args.reuse, "candidates.json")) as f:
            old = json.load(f)["sha256"]
        if old != out["sha256"]:
            raise SystemExit(f"--reuse {args.reuse} was trained on sample {old[:12]}, not this one")
    seps, toks = None, {}
    for name in args.candidates:
        spec, path = CANDIDATES[name], os.path.join(args.out, name, "tokenizer.json")
        src = os.path.join(args.reuse or "", name, "tokenizer.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if args.reuse and os.path.exists(src):
            shutil.copyfile(src, path)
            toks[name], out["candidates"][name] = Tokenizer.from_file(path), {**spec, "path": path, "reused": src}
            print(f"\n{name} {spec}: reused {src}")
            out["candidates"][name]["chars_per_token"] = sanity_check(toks[name])
            continue
        if spec.get("words") and seps is None:
            print(f"{WORD_SEP!r} already in the sample text: {sum(d.count(WORD_SEP) for d in docs):,} times")
            seps, out["newmm"] = word_separated(docs, workers=args.workers)
        t0 = time.perf_counter()
        if spec.get("unigram_of"):
            tok = unigram_from(toks[spec["unigram_of"]], seps, spec["pattern"], spec.get("max_space_run"), WORD_SEP)
        elif spec.get("seed_ratio"):
            seed = train(seps, int(spec["seed_ratio"] * args.vocab_size), args.min_frequency, spec["pattern"],
                         spec.get("max_space_run"), WORD_SEP, show_progress=False)
            print(f"\n{name}: seed BPE {seed.get_vocab_size():,} tokens in {time.perf_counter() - t0:.0f} s; pruning:")
            out["candidates"][name] = {"seed_tokens": seed.get_vocab_size()}
            tok = unigram_pruned(seed, seps, args.vocab_size, spec["pattern"], spec.get("max_space_run"), WORD_SEP)
        else:
            tok = train(seps if spec.get("words") else docs, args.vocab_size, args.min_frequency, spec["pattern"],
                        spec.get("max_space_run"), WORD_SEP if spec.get("words") else None, show_progress=False)
        tok.save(path)
        toks[name] = tok
        out["candidates"][name] = {**spec, **out["candidates"].get(name, {}), "path": path,
                                   "train_s": time.perf_counter() - t0}
        print(f"\n{name} {spec}: {tok.get_vocab_size():,} tokens in {out['candidates'][name]['train_s']:.0f} s -> "
              f"{path}")
        if spec.get("unigram_of"):
            scores = [x for _, x in json.loads(tok.to_str())["model"]["vocab"]]
            unused = out["candidates"][name]["unused_tokens"] = scores.count(min(scores))
            print(f"  {unused:,} of {len(scores):,} tokens never come out of {spec['unigram_of']} on the sample "
                  f"(special tokens included): lowest score")
        out["candidates"][name]["chars_per_token"] = sanity_check(tok)
    with open(os.path.join(args.out, "candidates.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Thai on a Windows console
    main()
