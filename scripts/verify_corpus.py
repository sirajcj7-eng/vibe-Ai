"""Verify a built corpus (Phase 7b.5, build plan step 6).

Checks meta.json consistency, token counts per source and group against
the rollover-adjusted targets, shard file integrity (uint16, vocabulary
range, EOS present) and a loader dry run over train and validation shards.
Exits non-zero when any check fails.

    python scripts/verify_corpus.py --root data/corpus
    python scripts/verify_corpus.py --root data/corpus_pilot --scale 0.01     # the pilot
    # in a fresh Kaggle session (downloads everything from the private repo first):
    python scripts/verify_corpus.py --pull --hf-repo <you>/corpus
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from vibe.buildmeta import META_FILE, group_report, load_json, plan_yaml, token_targets
from vibe.data import PackedLoader, iter_sequential, open_split
from vibe.sources import SOURCES, TOTAL_TOKENS, group_shares
from vibe.tokenizer import EOS_TOKEN, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
MAX_DOC_TOKENS = 5_000_000   # the largest documents seen are 16M characters; a
                             # budget may overshoot by one document


def check_shard(path: Path, eos_id: int, probe: int = 4_000_000) -> dict:
    """Head-and-tail integrity probe; the caller judges the facts."""
    arr = np.memmap(path, dtype="<u2", mode="r")
    head, tail = arr[:probe], arr[-probe:]
    return {
        "tokens": len(arr),
        "bytes_even": path.stat().st_size % 2 == 0,
        "max_token": int(max(head.max(initial=0), tail.max(initial=0))),
        "eos_in_tail": bool((tail == eos_id).any()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "data" / "corpus")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="scale the corpus was built at (0.01 for the pilot)")
    ap.add_argument("--plan", type=Path, default=ROOT / "data" / "commonpile_plan.yaml")
    ap.add_argument("--tokenizer", type=Path,
                    default=ROOT / "data" / "tokenizer" / "commonpile-16384.json")
    ap.add_argument("--hf-repo", default=None, help="private dataset repo, e.g. <you>/corpus")
    ap.add_argument("--pull", action="store_true",
                    help="download meta.json and every shard from the hub first")
    ap.add_argument("--shards-per-source", type=int, default=3,
                    help="shards sampled per source for the integrity probe")
    ap.add_argument("--dry-run-batches", type=int, default=5)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "corpus-verify.json")
    args = ap.parse_args()

    report: dict = {"scale": args.scale, "checks": [], "warnings": []}

    def check(name: str, ok: bool, detail: str = "") -> bool:
        report["checks"].append({"name": name, "ok": ok, "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
        return ok

    def warn(msg: str) -> None:
        report["warnings"].append(msg)
        print(f"  [WARN] {msg}")

    if args.pull:
        if not args.hf_repo:
            ap.error("--pull needs --hf-repo <user>/corpus")
        from vibe import hfup
        hfup.preflight(args.hf_repo)
        t0 = time.time()
        hfup.download_file(args.hf_repo, META_FILE, args.root)
        hfup.download_prefixes(args.hf_repo, [f"{s.key}/" for s in SOURCES], args.root)
        print(f"Downloaded the corpus from {args.hf_repo} in {time.time() - t0:.0f}s")

    tok = load_tokenizer(args.tokenizer)
    vocab_size = tok.get_vocab_size()
    eos_id = tok.token_to_id(EOS_TOKEN)
    print(f"Tokenizer {args.tokenizer.name}: vocab {vocab_size}, EOS id {eos_id}")

    # 1. meta.json is present and adds up
    meta_path = args.root / META_FILE
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} missing - nothing to verify")
    meta = load_json(meta_path)
    sources = meta["sources"]
    print("\nmeta.json:")
    check("all 21 sources present", set(sources) == {s.key for s in SOURCES},
          f"{len(sources)} present")
    check("train total matches the sum over sources",
          meta["totals"]["train_tokens"] == sum(r["train_tokens"] for r in sources.values()),
          f"{meta['totals']['train_tokens']:,}")
    check("val total matches the sum over sources",
          meta["totals"]["val_tokens"] == sum(r["val_tokens"] for r in sources.values()),
          f"{meta['totals']['val_tokens']:,}")
    check("val byte count present (bits-per-byte denominator)",
          meta["totals"]["val_bytes"] > 0, f"{meta['totals']['val_bytes']:,} bytes")
    for split in ("train", "val"):
        listed = meta[split]["shards"]
        missing = [s for s in listed if not (args.root / s).exists()]
        check(f"all {split} shards exist on disk", bool(listed) and not missing,
              f"{len(listed)} shards, {len(missing)} missing")
        on_disk = sum((args.root / s).stat().st_size for s in listed
                      if (args.root / s).exists()) // 2
        total = meta["totals"][f"{split}_tokens"]
        check(f"{split} total matches the shard files", on_disk == total,
              f"{on_disk:,} on disk vs {total:,} in meta")

    # 2. token counts against the rollover-adjusted targets
    targets = token_targets(plan_yaml(args.plan), args.scale)
    print("\nPer-source tokens (actual vs target):")
    for src in SOURCES:
        r = sources.get(src.key)
        want = targets.get(src.key, 0)
        if not r or not want:
            warn(f"{src.key} missing" if not r else f"{src.key} has a zero target")
            continue
        frac = r["train_tokens"] / want
        slack = MAX_DOC_TOKENS * args.scale / want
        check(f"{src.key} near target", 0.95 <= frac <= 1.02 + slack, f"{frac:.0%}")

    by_group = group_report(meta)
    members = Counter(s.group for s in SOURCES)
    print("\nBy group:")
    for group, share in group_shares().items():
        actual = by_group.get(group, 0) / TOTAL_TOKENS
        want = share * args.scale
        tol = 0.02 * args.scale + MAX_DOC_TOKENS * members[group] / TOTAL_TOKENS
        check(f"group {group} near {want:.2%} of the budget",
              abs(actual - want) <= tol, f"{actual:.2%}")

    # 3. shard integrity (sampled)
    print("\nShard integrity (sampled):")
    rng = random.Random(0)
    checked = 0
    for src in SOURCES:
        names = [s for s in meta["train"]["shards"] if s.startswith(f"{src.key}/")]
        for name in rng.sample(names, min(args.shards_per_source, len(names))):
            facts = check_shard(args.root / name, eos_id)
            checked += 1
            check(f"shard {name}",
                  facts["bytes_even"] and facts["max_token"] < vocab_size and facts["eos_in_tail"],
                  f"{facts['tokens']:,} tokens, max id {facts['max_token']}, EOS present")
    if not checked:
        warn("no shards checked")

    # 4. loader dry run
    print("\nLoader dry run:")
    try:
        train_stream, _ = open_split(args.root, "train")
        val_stream, _ = open_split(args.root, "val")
        check("train stream size matches meta", train_stream.total == meta["totals"]["train_tokens"],
              f"{train_stream.total:,}")
        check("val stream size matches meta", val_stream.total == meta["totals"]["val_tokens"],
              f"{val_stream.total:,}")
        loader = PackedLoader(train_stream, args.seq_len, args.batch_size, seed=0)
        shape = None
        for x, y in iter_sequential(val_stream, args.seq_len, args.batch_size, args.dry_run_batches):
            shape = tuple(x.shape), tuple(y.shape)
        check("validation batches readable", shape is not None, f"{shape}")
        x, y = loader.next_batch()
        check("PackedLoader yields inputs and shifted targets",
              x.shape == y.shape == (args.batch_size, args.seq_len)
              and bool((x[:, 1:] == y[:, :-1]).all()), f"{tuple(x.shape)}")
        tpb = meta["totals"]["val_tokens"] / meta["totals"]["val_bytes"]
        # about 0.28 for the real 16k tokenizer; anything near 0 or above 1
        # means the byte count is broken (1.0 is one token per byte)
        check("tokens per byte in a sane range", 0.1 < tpb < 1.0, f"{tpb:.3f}")
        train_total = meta["totals"]["train_tokens"]
        if train_total > 10_000_000:
            ratio = meta["totals"]["val_tokens"] / train_total
            # the validation split is 0.5% of documents by hash; a share far
            # above that means a source was over-read after its budget filled
            check("validation share is about 0.5% of train", 0.002 < ratio < 0.02,
                  f"{ratio:.3%}")
        else:
            warn("corpus too small for the validation-share check")
    except Exception as e:
        check("loader dry run", False, str(e)[:200])

    report["totals"] = meta["totals"]
    report["groups"] = by_group
    report["passed"] = sum(c["ok"] for c in report["checks"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    print(f"\n{report['passed']}/{len(report['checks'])} checks passed, "
          f"{len(report['warnings'])} warnings." + (f" Failed: {', '.join(failed)}" if failed else ""))
    print(f"Saved {args.out}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
