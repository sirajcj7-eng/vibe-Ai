"""Build the real training corpus from the Common Pile (Phase 7b.5, doc 008).

Per source: stream the planned shards (each from its start, up to its share
of the read plan), filter, decontaminate, tokenize with the real tokenizer,
write per-source uint16 train/val shards, and update meta.json and
build_state.json. With --upload, finished sources go to the private HF
dataset repo (same layout as the local root), so a dead Kaggle session
resumes with --pull.

    # pilot at 1% scale (about 47.5M tokens) under data/corpus_pilot, never uploaded:
    python scripts/build_corpus.py --pilot
    # specific sources at full scale, uploaded for resume:
    python scripts/build_corpus.py --sources cccc,youtube --upload --hf-repo <you>/corpus
    # whatever is left (state comes from the hub):
    python scripts/build_corpus.py --pull --upload --hf-repo <you>/corpus
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from vibe.buildmeta import (DONE_FILE, META_FILE, add_source, group_report,
                            load_or_init, load_state, mark_done, plan_yaml,
                            save_meta, save_state, token_targets)
from vibe.corpus import StratumBudget, TokenShardWriter, process_documents
from vibe.filters import CODE_LANGUAGE_TARGETS
from vibe.hfread import iter_shard, open_dataset, probe_strata
from vibe.readplan import plan_reads, stackexchange_shares
from vibe.sources import SOURCES
from vibe.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
STRATA_SOURCES = ("stackexchange", "stackv2_edu")
BYTES_PER_TOKEN = 3.6
READ_MARGIN = 1.5   # read more characters than the token budget should need; the
                    # StratumBudget is what actually stops the intake
DEFAULT_TOKENIZER = ROOT / "data" / "tokenizer" / "commonpile-16384.json"
DEFAULT_BLOCKLIST = ROOT / "data" / "blocklist" / "eval13.npy"


def build_budget(key: str, tokens: int, strata: dict | None = None) -> StratumBudget:
    """Token budget with the doc-008 stratum caps (fractions of the total).
    Every stratum gets its planned share, so the order in which the shards
    are read (and the read plan's safety margin) cannot starve a site or
    a language; code languages are renormalised over the ones present."""
    if key == "stackexchange":
        return StratumBudget(tokens, caps=stackexchange_shares(strata))
    if key == "stackv2_edu":
        present = [lang for lang in CODE_LANGUAGE_TARGETS if not strata or lang in strata]
        norm = sum(CODE_LANGUAGE_TARGETS[lang] for lang in present)
        caps = {lang: CODE_LANGUAGE_TARGETS[lang] / norm for lang in present}
        return StratumBudget(tokens, caps=caps, exclusive=True)
    return StratumBudget(tokens)


def process_source(src, info: dict, tokens_target: int, tok, blocklist,
                   root: Path) -> dict:
    """Stream, filter, tokenize and write one source. Returns the record
    that goes into meta.json (shard paths relative to the corpus root)."""
    t0 = time.time()
    ds, n_shards = open_dataset(info["repo"], info["revision"])
    if n_shards != info["shards"]:
        print(f"  warning: {src.key} has {n_shards} shards, plan says {info['shards']}")
    strata = None
    if src.key in STRATA_SOURCES:
        strata, mixed, errors = probe_strata(ds, src.key, n_shards)
        if mixed or errors:
            print(f"  warning: {src.key} mixed shards {mixed}, probe errors {errors}")

    quota_chars = int(tokens_target * BYTES_PER_TOKEN * READ_MARGIN)
    # Stratified sources need many shards (one site or language each); plain
    # sources need few, because every shard read streams the whole shard and
    # the pilot showed their usable text is spread evenly through it
    max_shards = 24 if src.key in STRATA_SOURCES else 6
    items = plan_reads(src.key, quota_chars, n_shards, strata, max_shards=max_shards, seed=0)
    budget = build_budget(src.key, tokens_target, strata)
    train_w = TokenShardWriter(root, f"{src.key}/train", src.key)
    val_w = TokenShardWriter(root, f"{src.key}/val", src.key)

    docs_seen, val_tokens, val_bytes = 0, 0, 0
    drops: Counter = Counter()
    for it in items:
        res = process_documents(src.key, iter_shard(ds, n_shards, it.shard), tok,
                                budget, train_w, val_w, blocklist=blocklist,
                                max_chars=it.quota)
        docs_seen += res.docs_seen
        val_tokens += res.val_tokens
        val_bytes += res.val_bytes
        drops.update(res.drops)
        if budget.done:
            break

    train_names = train_w.close()
    val_names = val_w.close()
    top = ", ".join(f"{k}={v}" for k, v in drops.most_common(4)) or "-"
    print(f"  {src.key}: {budget.used_total:,} / {tokens_target:,} train tokens, "
          f"{docs_seen:,} docs read, {val_tokens:,} val tokens, "
          f"{time.time() - t0:.0f}s | drops: {top}", flush=True)
    if not budget.done:
        print(f"  warning: {src.key} reached only "
              f"{budget.used_total * 100 // max(tokens_target, 1)}% of its budget")
    return {
        "repo": info["repo"], "revision": info["revision"],
        "target_tokens": tokens_target, "train_tokens": budget.used_total,
        "train_tokens_by_stratum": dict(budget.used),
        "val_tokens": val_tokens, "val_bytes": val_bytes,
        "docs_seen": docs_seen, "shards_used": len(items),
        "drops": dict(drops), "seconds": round(time.time() - t0, 1),
        "train_shards": train_names, "val_shards": val_names,
    }


def pilot_speed() -> dict[str, float]:
    """Seconds per million tokens measured by the pilot build, if its report
    is in the repo. Used to build the slowest sources first and to estimate
    whether a source still fits into the session."""
    path = ROOT / "results" / "pilot-build-report.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("seconds_per_million_tokens", {})
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=ROOT / "data" / "commonpile_plan.yaml")
    ap.add_argument("--root", type=Path, default=None,
                    help="default: data/corpus (pilot: data/corpus_pilot)")
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--blocklist", type=Path, default=DEFAULT_BLOCKLIST)
    ap.add_argument("--sources", default="", help="comma-separated subset (default: all not done)")
    ap.add_argument("--pilot", action="store_true",
                    help="small-scale dry run of every source, kept apart from the real corpus")
    ap.add_argument("--scale", type=float, default=0.01, help="pilot scale (default 1%%)")
    ap.add_argument("--report", type=Path, default=ROOT / "results" / "pilot-build-report.json",
                    help="pilot only")
    ap.add_argument("--upload", action="store_true",
                    help="upload finished sources (needs the HF_TOKEN secret)")
    ap.add_argument("--hf-repo", default=None, help="private dataset repo, e.g. <you>/corpus")
    ap.add_argument("--pull", action="store_true",
                    help="fetch meta.json and build_state.json from the hub before starting")
    ap.add_argument("--force", action="store_true", help="rebuild sources marked done")
    ap.add_argument("--max-hours", type=float, default=9.5,
                    help="stop before starting a source that would not finish "
                         "within this many hours (Kaggle sessions last 12)")
    args = ap.parse_args()

    if (args.upload or args.pull) and not args.hf_repo:
        ap.error("--upload and --pull need --hf-repo <user>/corpus")
    if args.pilot and args.upload:
        ap.error("the pilot is never uploaded; drop --pilot for the real build")
    root = args.root or ROOT / "data" / ("corpus_pilot" if args.pilot else "corpus")

    if not args.tokenizer.exists():
        raise SystemExit(f"tokenizer not found: {args.tokenizer}\n"
                         "run scripts/train_real_tokenizer.py first")
    tok = load_tokenizer(args.tokenizer)
    blocklist = None
    if args.blocklist.exists():
        from vibe.decontam import Blocklist
        blocklist = Blocklist.load(args.blocklist)
        print(f"Blocklist: {len(blocklist.hashes):,} hashes")
    elif not args.pilot:
        raise SystemExit(f"blocklist not found: {args.blocklist}\n"
                         "run scripts/build_blocklist.py first (the pilot may skip it)")
    else:
        print("No blocklist found; pilot runs without decontamination.")

    plan = plan_yaml(args.plan)
    scale = args.scale if args.pilot else 1.0
    targets = token_targets(plan, scale)
    if args.pilot:
        print(f"PILOT at {scale:.2%}: {sum(targets.values()) / 1e6:.1f}M tokens planned, "
              f"written to {root}")

    hfup = None
    if args.pull or args.upload:
        from vibe import hfup
        hfup.preflight(args.hf_repo)   # a bad token must fail now, not after hours
    root.mkdir(parents=True, exist_ok=True)
    if args.pull:
        for name in (META_FILE, DONE_FILE):
            if hfup.pull_file(args.hf_repo, name, root):
                print(f"pulled {name} from {args.hf_repo}")
            else:
                print(f"{name} is not on {args.hf_repo} yet (first run)")

    meta = load_or_init(root, args.tokenizer.name)
    state = load_state(root)

    wanted = {k.strip() for k in args.sources.split(",") if k.strip()}
    speed = pilot_speed()
    todo = []
    for src in SOURCES:
        if wanted and src.key not in wanted:
            continue
        if not args.force and not args.pilot and state["done"].get(src.key, {}).get("uploaded"):
            continue
        todo.append(src)
    if not todo:
        print(f"Nothing to do: every requested source is done. "
              f"{meta['totals']['train_tokens']:,} train tokens so far.")
        return 0
    # slowest first: a session that ends early must lose the cheap sources,
    # never the expensive ones it already spent hours on
    todo.sort(key=lambda s: -speed.get(s.key, 0.0))

    t_start = time.time()
    print(f"Building {len(todo)} source(s){' with upload' if args.upload else ''}\n")
    finished, short = [], []
    for src in todo:
        eta_h = speed.get(src.key, 0.0) * targets[src.key] / 1e6 / 3600
        elapsed_h = (time.time() - t_start) / 3600
        if finished and elapsed_h + max(eta_h, 0.25) > args.max_hours:
            print(f"\nStopping before {src.key}: about {eta_h:.1f} h left for it but only "
                  f"{args.max_hours - elapsed_h:.1f} h of session. Run the same command again.")
            break
        try:
            result = process_source(src, plan[src.key], targets[src.key],
                                    tok, blocklist, root)
        except Exception as e:
            print(f"{src.key} FAILED: {str(e)[:300]}", flush=True)
            state.setdefault("failed", {})[src.key] = str(e)[:300]
            save_state(root, state)
            continue

        train_shards, val_shards = result.pop("train_shards"), result.pop("val_shards")
        add_source(meta, src.key, result, train_shards, val_shards)
        save_meta(root, meta)
        state.get("failed", {}).pop(src.key, None)
        mark_done(state, src.key, result, uploaded=args.upload)
        state["groups"] = group_report(meta)
        save_state(root, state)
        finished.append(src.key)
        want = targets[src.key]
        if want and result["train_tokens"] < 0.95 * want:
            short.append(f"{src.key}={result['train_tokens'] * 100 // want}%")

        if args.upload:
            for rel in (*train_shards, *val_shards):
                hfup.upload_file(root / rel, args.hf_repo, rel)
            hfup.upload_file(root / META_FILE, args.hf_repo, META_FILE)
            hfup.upload_file(root / DONE_FILE, args.hf_repo, DONE_FILE)
            print(f"  uploaded {len(train_shards) + len(val_shards)} shards", flush=True)

    failed = len(todo) - len(finished)
    print(f"\nThis run: {len(finished)} source(s) finished"
          + (f", {failed} failed" if failed else ""))
    print(f"Corpus so far: {meta['totals']['train_tokens']:,} train tokens, "
          f"{meta['totals']['val_tokens']:,} val tokens")
    by_group = group_report(meta)
    if by_group:
        print("By group: " + ", ".join(f"{g}={t / 1e6:.1f}M" for g, t in by_group.items()))
    if short:
        print(f"Under 95% of target: {', '.join(short)} (their read plans ran out of shards)")

    if args.pilot:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "scale": scale, "targets": targets, "totals": meta["totals"],
            "groups": by_group, "sources": meta["sources"],
            "tokenizer": args.tokenizer.name, "under_95_percent": short,
            "seconds_per_million_tokens": {
                k: round(1e6 * r["seconds"] / r["train_tokens"], 1)
                for k, r in meta["sources"].items() if r["train_tokens"]
            },
        }, indent=2), encoding="utf-8")
        print(f"Saved {args.report}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
