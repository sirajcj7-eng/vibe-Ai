"""Build the 13-gram contamination blocklist from every eval set (doc 008).

Covers the splits we actually score: validation and test of the multiple-
choice benchmarks, the LAMBADA test set, all 67 BLiMP subsets and our own
fixed prompts. --include-train also blocks their train splits (about five
times larger; those splits are never scored, so it is off by default).
Re-run with --extra when custom math or code tests are added.

Run on Kaggle (Internet on, no accelerator):
    python scripts/build_blocklist.py
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from vibe.decontam import NGRAM, Blocklist, ngram_hashes
from vibe.evalsets import arc_texts, blimp_texts, hellaswag_texts, piqa_texts, sciq_texts

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SETS = ("hellaswag", "piqa", "arc_easy", "sciq", "lambada", "blimp")
PIQA_ZIP = "https://storage.googleapis.com/ai2-mosaic/public/physicaliqa/physicaliqa-train-dev.zip"
PIQA_TESTS = "https://yonatanbisk.com/piqa/data/tests.jsonl"


def load_piqa(include_train: bool) -> list[str]:
    """ybisk/piqa is a script-only dataset, which current `datasets` releases
    will not run; take the same files from the publishers instead."""
    def rows(raw: bytes) -> list[dict]:
        return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

    out: list[str] = []
    with urllib.request.urlopen(PIQA_ZIP, timeout=120) as r:
        archive = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in (["train.jsonl"] if include_train else []) + ["dev.jsonl"]:
        member = next(n for n in archive.namelist() if n.endswith("/" + name))
        out += [t for row in rows(archive.read(member)) for t in piqa_texts(row)]
    with urllib.request.urlopen(PIQA_TESTS, timeout=120) as r:
        out += [t for row in rows(r.read()) for t in piqa_texts(row)]
    return out


def load_eval_sets(include_train: bool) -> dict[str, list[str]]:
    from datasets import get_dataset_config_names, load_dataset

    sets: dict[str, list[str]] = {}
    scored = ("validation", "test") + (("train",) if include_train else ())

    def rows(repo: str, split: str, config: str | None = None) -> list[dict]:
        return list(load_dataset(repo, config, split=split) if config
                    else load_dataset(repo, split=split))

    def attempt(name: str, load) -> None:
        try:
            sets[name] = load()
        except Exception as e:  # reported at the end; the script then exits non-zero
            print(f"  {name} FAILED: {str(e)[:160]}", flush=True)

    attempt("hellaswag", lambda: [t for sp in scored for r in rows("Rowan/hellaswag", sp)
                                  for t in hellaswag_texts(r)])
    attempt("piqa", lambda: load_piqa(include_train))
    attempt("arc_easy", lambda: [t for sp in scored
                                 for r in rows("allenai/ai2_arc", sp, "ARC-Easy")
                                 for t in arc_texts(r)])
    attempt("sciq", lambda: [t for sp in scored for r in rows("allenai/sciq", sp)
                             for t in sciq_texts(r)])
    attempt("lambada", lambda: [r["text"] for r in rows("EleutherAI/lambada_openai", "test", "en")])
    attempt("blimp", lambda: [t for c in get_dataset_config_names("nyu-mll/blimp")
                              for r in rows("nyu-mll/blimp", "train", c)
                              for t in blimp_texts(r)])
    return sets


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "blocklist" / f"eval{NGRAM}.npy")
    ap.add_argument("--include-train", action="store_true",
                    help="also block the train splits of the multiple-choice benchmarks "
                         "(about five times bigger; use a different --out)")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="extra text files (custom math/code tests), one document per line")
    args = ap.parse_args()

    t0 = time.time()
    sets = load_eval_sets(args.include_train)
    prompts = ROOT / "data" / "eval" / "prompts.txt"
    if prompts.exists():
        sets["our_prompts"] = [ln.strip() for ln in prompts.read_text(encoding="utf-8").splitlines()
                               if ln.strip() and not ln.startswith("#")]
    for p in args.extra:
        sets.setdefault("extra", []).extend(
            ln.strip() for ln in Path(p).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#"))

    per_set, parts = {}, []
    for name, texts in sets.items():
        hashes = [ngram_hashes(t) for t in texts]
        per_set[name] = {"texts": len(texts), "ngrams": sum(len(h) for h in hashes)}
        parts += hashes
    bl = Blocklist(np.concatenate(parts) if parts else np.empty(0, dtype=np.uint64))
    n = bl.save(args.out)

    missing = [s for s in EXPECTED_SETS if s not in sets]
    report = {
        "ngram": NGRAM, "include_train": args.include_train, "sets": per_set,
        "hashes": n, "file_mb": round(args.out.stat().st_size / 1e6, 1),
        "seconds": round(time.time() - t0, 1), "missing_sets": missing,
    }
    print(f"\nBlocklist: {n:,} hashes ({report['file_mb']} MB) in {report['seconds']}s")
    print(f"{'set':<14}{'texts':>8}{'13-grams':>11}")
    for name, r in per_set.items():
        note = "  (items shorter than 13 words: this method cannot see them)" if not r["ngrams"] else ""
        print(f"{name:<14}{r['texts']:>8,}{r['ngrams']:>11,}{note}")
    if missing:
        print(f"WARNING - sets NOT covered: {', '.join(missing)}")

    out_json = ROOT / "results" / "blocklist-report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {args.out} and {out_json}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
