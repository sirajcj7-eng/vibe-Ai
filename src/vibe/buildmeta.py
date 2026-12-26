"""Build-state and meta.json bookkeeping for the real corpus (doc 008).

meta.json follows the contract in vibe/data.py open_split:
  train.shards / val.shards are lists of paths relative to the corpus root;
  val.tokens and val.bytes carry the bits-per-byte denominator.
Per-source validation shards are also listed under val_by_source so
per-domain loss can be reported.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from vibe.readplan import allocate_with_rollover
from vibe.sources import SOURCES, TOTAL_TOKENS

DONE_FILE = "build_state.json"
META_FILE = "meta.json"
SAFETY = 0.5              # trust only half of the rough availability estimate
MIN_EST_TOKENS_B = 0.02   # estimates of 0.0 for tiny sources are rounding, not zero


def token_targets(plan: dict, scale: float = 1.0) -> dict[str, int]:
    """Rollover-adjusted token targets per source (doc 008): a source is
    capped at half its estimated availability, and the shortfall moves to
    the other sources of its group. Availability does not shrink with the
    corpus, so a pilot meets the same caps as the full build."""
    targets = {s.key: s.share * TOTAL_TOKENS * scale for s in SOURCES}
    available = {s.key: max(plan[s.key].get("est_tokens_b", 0.0), MIN_EST_TOKENS_B)
                 * 1e9 * SAFETY for s in SOURCES}
    final = allocate_with_rollover(targets, available, {s.key: s.group for s in SOURCES})
    return {k: int(round(v)) for k, v in final.items()}


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def init_meta(tokenizer: str, dataset_version: str = "commonpile-v1") -> dict:
    return {
        "dataset_version": dataset_version,
        "tokenizer": tokenizer,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "totals": {"train_tokens": 0, "val_tokens": 0, "val_bytes": 0, "docs": 0},
        "train": {"shards": []},
        "val": {"shards": [], "tokens": 0, "bytes": 0},
        "val_by_source": {},
        "sources": {},
    }


def load_or_init(root: Path, tokenizer: str) -> dict:
    path = Path(root) / META_FILE
    if path.exists():
        return load_json(path)
    return init_meta(tokenizer)


def save_meta(root: Path, meta: dict) -> None:
    path = Path(root) / META_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_state(root: Path) -> dict:
    path = Path(root) / DONE_FILE
    if path.exists():
        return load_json(path)
    return {"done": {}}


def save_state(root: Path, state: dict) -> None:
    path = Path(root) / DONE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def mark_done(state: dict, key: str, result: dict, uploaded: bool) -> None:
    state["done"][key] = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_tokens": result["train_tokens"],
        "uploaded": uploaded,
    }


def add_source(meta: dict, key: str, result: dict,
               train_shards: list[str], val_shards: list[str]) -> None:
    """Fold one finished source into meta.json (idempotent per source: any
    earlier entry for the same source is replaced first)."""
    prev = meta["sources"].pop(key, None)
    if prev:
        meta["train"]["shards"] = [s for s in meta["train"]["shards"] if not s.startswith(f"{key}/")]
        meta["val"]["shards"] = [s for s in meta["val"]["shards"] if not s.startswith(f"{key}/")]
        meta["totals"]["train_tokens"] -= prev.get("train_tokens", 0)
        meta["totals"]["val_tokens"] -= prev.get("val_tokens", 0)
        meta["totals"]["val_bytes"] -= prev.get("val_bytes", 0)
        meta["totals"]["docs"] -= prev.get("docs_seen", 0)
        meta["val"]["tokens"] -= prev.get("val_tokens", 0)
        meta["val"]["bytes"] -= prev.get("val_bytes", 0)
    meta["sources"][key] = result
    meta["train"]["shards"].extend(train_shards)
    meta["val"]["shards"].extend(val_shards)
    meta["val_by_source"][key] = {"shards": val_shards, "tokens": result["val_tokens"]}
    meta["totals"]["train_tokens"] += result["train_tokens"]
    meta["totals"]["val_tokens"] += result["val_tokens"]
    meta["totals"]["val_bytes"] += result["val_bytes"]
    meta["val"]["tokens"] += result["val_tokens"]      # bits-per-byte denominator
    meta["val"]["bytes"] += result["val_bytes"]
    meta["totals"]["docs"] += result["docs_seen"]


def group_report(meta: dict) -> dict[str, int]:
    groups: dict[str, int] = {}
    for s in SOURCES:
        r = meta["sources"].get(s.key)
        if r:
            groups[s.group] = groups.get(s.group, 0) + r["train_tokens"]
    return groups


def plan_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["sources"]
