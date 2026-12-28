"""Re-encode a kaen-data-v2 directory with another tokenizer (CPU): the same text, document for document, in the same
order and the same files.

train.bin and val_v2.bin are cut into their sources by the manifest.json beside them (train_order; each source's
train_tokens / val_tokens, ending in the one <|eos|> that encode_to_bin adds after a file); val.bin (v1's yardstick)
is one piece. Each piece without that last <|eos|> is decoded with --from (the tokenizer the data is in) into a text
file under --tmp, as prepare_data wrote it ("doc<|eos|>\\n" ...), and encoded with train_tokenizer.encode_to_bin, as
kaen-data-v2 was built. The new ids must decode back to that text (sha256), or the run stops. Writes to --out only:
train.bin, val_v2.bin, val.bin, manifest.json (kaen-data-v2's with the new token counts and file hashes, plus
"reencode": where from, the text of each piece) and tokenizer.json (--tokenizer).

    python scripts/reencode_data.py --data /kaggle/input/kaen-data-v2 --tokenizer tokenizers/D3/tokenizer.json \\
        --out /kaggle/working --tmp /tmp/kaen_reencode
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_tokenizer import SPECIAL_TOKENS, encode_to_bin  # noqa: E402

FILES = (("train.bin", "train_tokens"), ("val_v2.bin", "val_tokens"), ("val.bin", None))  # None: one piece


def text_of(tok: Tokenizer, ids: np.ndarray, path: str | None = None, batch: int = 20_000) -> tuple[str, int]:
    """sha256 and UTF-8 bytes of the text of ids: the ids between <|eos|>s decoded batch by batch (so RAM stays
    bounded), joined by "<|eos|>"; written to path as well if given."""
    eos = tok.token_to_id("<|eos|>")
    sep, cuts = tok.id_to_token(eos).encode(), [-1, *np.flatnonzero(ids == eos).tolist(), len(ids)]
    h, n, f = hashlib.sha256(), 0, open(path, "wb") if path else None
    for k in range(0, len(cuts) - 1, batch):
        part = [ids[a + 1 : b].tolist() for a, b in zip(cuts[k : k + batch], cuts[k + 1 : k + batch + 1])]
        text = sep.join(t.encode() for t in tok.decode_batch(part, skip_special_tokens=False))
        text += sep if k + batch < len(cuts) - 1 else b""
        h.update(text)
        n += len(text)
        if f:
            f.write(text)
    if f:
        f.close()
    return h.hexdigest(), n


def reencode(ids: np.ndarray, old: Tokenizer, new: Tokenizer, tmp: str, name: str) -> tuple[str, dict]:
    """ids (one piece, ending in <|eos|>) in new's ids: a .bin under tmp, and what it holds."""
    assert len(ids) and ids[-1] == old.token_to_id("<|eos|>"), f"{name} does not end in <|eos|>"
    txt, out = os.path.join(tmp, f"{name}.txt"), os.path.join(tmp, f"{name}.bin")
    t0 = time.perf_counter()
    sha, nbytes = text_of(old, ids[:-1], txt)
    n = encode_to_bin(new, [txt], out)
    back = np.fromfile(out, dtype=np.uint16)
    assert back[-1] == new.token_to_id("<|eos|>") and text_of(new, back[:-1])[0] == sha, \
        f"{name}: the new ids do not decode back to the text"
    os.remove(txt)
    r = {"tokens": n, "old_tokens": len(ids), "text_bytes": nbytes, "text_sha256": sha,
         "seconds": round(time.perf_counter() - t0, 1)}
    print(f"{name}: {nbytes / 1e6:,.1f} MB of text, {len(ids):,} -> {n:,} tokens ({n / len(ids) - 1:+.2%}), "
          f"{nbytes / n:.2f} B/tok, {r['seconds']:.0f} s, decodes back exactly")
    return out, r


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a kaen-data-v2 directory: train.bin, val_v2.bin, val.bin, manifest")
    ap.add_argument("--tokenizer", required=True, help="the new tokenizer.json")
    ap.add_argument("--from", dest="old", default=os.path.join(ROOT, "tokenizer", "tokenizer.json"),
                    help="the tokenizer --data is encoded with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True, help="text and per-piece .bin files while they are needed")
    args = ap.parse_args(argv)

    old, new = Tokenizer.from_file(args.old), Tokenizer.from_file(args.tokenizer)
    for t in SPECIAL_TOKENS:  # the training code's pad / eos ids stay as they were
        assert new.token_to_id(t) == old.token_to_id(t), f"{t}: id {new.token_to_id(t)}, was {old.token_to_id(t)}"
    with open(os.path.join(args.data, "manifest.json")) as f:
        m = json.load(f)
    done = m.get("reencode")  # --data is itself a re-encode: decoding it with another tokenizer would make garbage
    assert not done or sha256(args.old) == done["tokenizer_sha256"], \
        f"{args.data} is in the ids of tokenizer {done['tokenizer_sha256'][:12]}, not of --from {args.old}"
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.tmp, exist_ok=True)
    t0, files, pieces = time.perf_counter(), {}, {}
    for fname, key in FILES:
        ids = np.memmap(os.path.join(args.data, fname), dtype=np.uint16, mode="r")
        names = m["train_order"] if key else [fname[:-4]]
        bounds = np.cumsum([0, *([m["sources"][s][key] for s in names] if key else [len(ids)])])
        assert bounds[-1] == len(ids), f"{fname}: {len(ids):,} tokens, its manifest's sources {bounds[-1]:,}"
        with open(os.path.join(args.out, fname), "wb") as f:
            for s, a, b in zip(names, bounds, bounds[1:]):
                part, pieces[f"{fname} {s}"] = reencode(ids[a:b], old, new, args.tmp, f"{fname[:-4]}_{s}")
                with open(part, "rb") as src:
                    shutil.copyfileobj(src, f, 1 << 24)
                os.remove(part)
                if key:
                    m["sources"][s][key] = pieces[f"{fname} {s}"]["tokens"]
        path = os.path.join(args.out, fname)
        files[fname] = {"tokens": os.path.getsize(path) // 2, "sha256": sha256(path)}
        print(f"{fname}: {files[fname]['tokens']:,} tokens, sha256 {files[fname]['sha256'][:12]}")
    shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer.json"))
    git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    m["reencode"] = {"git": git.stdout.strip() or None, "tokenizer_sha256": sha256(args.tokenizer),
                     "from": {"tokenizer_sha256": sha256(args.old), "files": m.get("files"),
                              **({"reencode": done} if done else {})}, "pieces": pieces,
                     "seconds": round(time.perf_counter() - t0)}
    m["files"] = files
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(m, f, indent=1)
    old_n, new_n = (sum(p[k] for p in pieces.values()) for k in ("old_tokens", "tokens"))
    print(f"all: {old_n:,} -> {new_n:,} tokens ({new_n / old_n - 1:+.2%}) in {m['reencode']['seconds'] / 60:.0f} min "
          f"-> {args.out}")
    return m


if __name__ == "__main__":
    main()
