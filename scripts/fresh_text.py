"""Text no model can have trained on: Wikipedia articles created on or after --since (the plain text of their current
revision, from the MediaWiki API), one JSON line each: {"source", "text", "title", "pageid", "created"}, the input
of scoreboard.py --data. Articles in the order they were created; redirects, pages since deleted and stubs under
--min-bytes left out; each source stops at --max-bytes of text. A new article may still retell what older text said
(a translation of an older article in another language): the text itself is new, its facts may not be.

    python scripts/fresh_text.py --since 2026-06-01 --wiki th=thai_fresh en=english_fresh --out fresh.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "kaen-eval/0.1 (research script)"  # a generic client name: no contact details


def get(lang: str, params: dict, retries: int = 5) -> dict:
    """One MediaWiki API call on lang.wikipedia.org; waits and retries when the servers are lagged or busy."""
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {**params, "format": "json", "formatversion": 2, "maxlag": 5})
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                d = json.load(r)
            if d.get("error", {}).get("code") != "maxlag":
                assert "error" not in d, f"{url}: {d['error']}"
                return d
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        time.sleep(5 * 2 ** i)
    raise RuntimeError(f"{url}: no answer after {retries} tries")


def created(lang: str, since: str, fetch=get):
    """(pageid, title, timestamp) of every main-namespace page created on or after since (YYYY-MM-DD), oldest first."""
    params = {"action": "query", "list": "logevents", "letype": "create", "lenamespace": 0, "ledir": "newer",
              "lestart": f"{since}T00:00:00Z", "lelimit": 500, "leprop": "ids|title|timestamp"}
    while True:
        d = fetch(lang, params)
        for e in d["query"]["logevents"]:
            yield e["pageid"], e["title"], e["timestamp"]
        if "continue" not in d:
            return
        params = {**params, **d["continue"]}


def article(lang: str, pageid: int, fetch=get) -> str | None:
    """The plain text of a page's current revision (headings as plain lines); None for a redirect or a deleted page."""
    d = fetch(lang, {"action": "query", "prop": "extracts|info", "explaintext": 1, "exsectionformat": "plain",
                     "pageids": pageid})
    p = d["query"]["pages"][0]  # whole-article extracts come one page a request
    return None if p.get("missing") or p.get("redirect") else p.get("extract", "").strip()


def collect(lang: str, source: str, since: str, max_bytes: int, min_bytes: int, fetch=get) -> list[dict]:
    """Articles of lang.wikipedia created since, oldest first, until max_bytes of text. Pages are checked 50 at a
    request first: redirects, deleted pages and those whose wikitext is under min_bytes (their plain text is
    shorter still) are never fetched."""
    out, n, looked, pages = [], 0, 0, ((i, t, ts) for i, t, ts in created(lang, since, fetch) if i)
    while n < max_bytes:
        batch = list(dict((i, (t, ts)) for i, t, ts in itertools.islice(pages, 50)).items())
        if not batch:
            break
        looked += len(batch)
        info = {p["pageid"]: p for p in fetch(lang, {"action": "query", "prop": "info",
                                                     "pageids": "|".join(str(i) for i, _ in batch)})["query"]["pages"]
                if not p.get("missing") and not p.get("redirect") and p.get("length", 0) >= min_bytes}
        for pageid, (title, ts) in batch:
            text = article(lang, pageid, fetch) if pageid in info and n < max_bytes else None
            if text and len(text.encode()) >= min_bytes:
                out.append({"source": source, "text": text, "title": title, "pageid": pageid, "created": ts})
                n += len(text.encode())
    print(f"{lang}.wikipedia -> {source}: {len(out):,} articles created since {since}, {n:,} bytes "
          f"({looked:,} new pages looked at)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", required=True, help="YYYY-MM-DD: after every model's training data")
    ap.add_argument("--wiki", nargs="+", default=["th=thai_fresh", "en=english_fresh"], help="LANG=SOURCE")
    ap.add_argument("--max-bytes", type=int, default=2_000_000, help="text per source")
    ap.add_argument("--min-bytes", type=int, default=2_000, help="shorter articles (stubs) are left out")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [r for spec in args.wiki for r in collect(*spec.split("=", 1), args.since, args.max_bytes, args.min_bytes)]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{args.out}: {len(rows):,} articles, sha256 {hashlib.sha256(open(args.out, 'rb').read()).hexdigest()[:12]}")


if __name__ == "__main__":
    main()
