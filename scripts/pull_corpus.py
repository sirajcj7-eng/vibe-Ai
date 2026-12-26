"""Download the built corpus from the private HF dataset repo (before training).

    python scripts/pull_corpus.py --hf-repo <you>/corpus
    python scripts/pull_corpus.py --hf-repo <you>/corpus --sources cccc,youtube
"""
from __future__ import annotations

import argparse
from pathlib import Path

from vibe import hfup
from vibe.buildmeta import META_FILE, load_json
from vibe.sources import SOURCES

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", required=True, help="private dataset repo, e.g. <you>/corpus")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "corpus")
    ap.add_argument("--sources", default="", help="comma-separated subset (default: everything)")
    args = ap.parse_args()

    hfup.preflight(args.hf_repo)
    args.out.mkdir(parents=True, exist_ok=True)
    hfup.download_file(args.hf_repo, META_FILE, args.out)
    wanted = {k.strip() for k in args.sources.split(",") if k.strip()}
    prefixes = [f"{s.key}/" for s in SOURCES if not wanted or s.key in wanted]
    print(f"Downloading {len(prefixes)} source(s) from {args.hf_repo} ...", flush=True)
    hfup.download_prefixes(args.hf_repo, prefixes, args.out)

    meta = load_json(args.out / META_FILE)
    present = [s for s in SOURCES if (args.out / f"{s.key}").exists()]
    total = sum(meta["sources"][s.key]["train_tokens"] for s in present if s.key in meta["sources"])
    print(f"Local: {len(present)} source(s), {total:,} training tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
