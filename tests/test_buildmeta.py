import json

import pytest

from vibe.buildmeta import (add_source, group_report, init_meta, load_or_init,
                            mark_done, save_meta, token_targets)
from vibe.sources import SOURCES, group_shares


def full_plan(**est) -> dict:
    return {s.key: {"est_tokens_b": est.get(s.key, 10.0)} for s in SOURCES}


def make_result(train=1_000_000, val=5_000, val_bytes=20_000, docs=1_000):
    return {"train_tokens": train, "val_tokens": val, "val_bytes": val_bytes,
            "docs_seen": docs}


def test_token_targets_match_shares_when_everything_is_available():
    targets = token_targets(full_plan())
    assert sum(targets.values()) == pytest.approx(4_750_000_000, rel=0.001)  # 95% + reserve
    for s in SOURCES:
        assert targets[s.key] == pytest.approx(s.share * 5_000_000_000, rel=0.01)


def test_token_targets_scale_is_applied_exactly_once():
    full = token_targets(full_plan())
    pilot = token_targets(full_plan(), scale=0.01)
    assert set(pilot) == set(full) == {s.key for s in SOURCES}
    assert sum(pilot.values()) == pytest.approx(sum(full.values()) * 0.01, rel=0.002)
    assert pilot["cccc"] == 7_000_000


def test_token_targets_rollover_moves_shortfall_within_group():
    # libretexts (3%) is nearly out of data; the shortfall must land on the
    # other web_spoken_edu sources, never outside the group.
    targets = token_targets(full_plan(libretexts=0.03))
    group = [s for s in SOURCES if s.group == "web_spoken_edu"]
    planned = sum(round(s.share * 5e9) for s in group)
    got = sum(targets[s.key] for s in group)
    assert got == pytest.approx(planned, rel=0.01)
    capped = targets["libretexts"]
    assert capped <= 0.03 * 5e9 * 0.5 * 1.01   # SAFETY cap on availability
    others = sum(targets[s.key] for s in group if s.key != "libretexts")
    assert others > sum(round(s.share * 5e9) for s in group if s.key != "libretexts")


def test_add_source_accumulates_totals_and_shard_lists():
    meta = init_meta("commonpile-16384.json")
    add_source(meta, "cccc", make_result(), ["cccc/train/cccc_000.bin"], ["cccc/val/cccc_000.bin"])
    add_source(meta, "youtube", make_result(train=2_000_000),
               ["youtube/train/youtube_000.bin"], ["youtube/val/youtube_000.bin"])
    assert meta["totals"]["train_tokens"] == 3_000_000
    assert meta["totals"]["val_tokens"] == 10_000
    assert meta["totals"]["val_bytes"] == 40_000
    assert meta["totals"]["docs"] == 2_000
    assert meta["val"]["tokens"] == 10_000 and meta["val"]["bytes"] == 40_000
    assert meta["train"]["shards"] == ["cccc/train/cccc_000.bin", "youtube/train/youtube_000.bin"]
    assert meta["val_by_source"]["youtube"] == {
        "shards": ["youtube/val/youtube_000.bin"], "tokens": 5_000}


def test_add_source_is_idempotent_per_source():
    meta = init_meta("t.json")
    add_source(meta, "cccc", make_result(), ["cccc/train/a.bin"], ["cccc/val/a.bin"])
    # rebuild of the same source replaces the old entry instead of stacking
    add_source(meta, "cccc", make_result(train=500_000), ["cccc/train/b.bin"], ["cccc/val/b.bin"])
    assert meta["totals"]["train_tokens"] == 500_000
    assert meta["totals"]["docs"] == 1_000
    assert meta["val"]["tokens"] == 5_000 and meta["val"]["bytes"] == 20_000
    assert meta["train"]["shards"] == ["cccc/train/b.bin"]
    assert not any(s.startswith("cccc/val/a") for s in meta["val"]["shards"])


def test_save_and_reload_roundtrip(tmp_path):
    meta = init_meta("t.json")
    add_source(meta, "cccc", make_result(), ["cccc/train/a.bin"], ["cccc/val/a.bin"])
    save_meta(tmp_path, meta)
    loaded = load_or_init(tmp_path, "t.json")
    assert json.loads((tmp_path / "meta.json").read_text()) == loaded
    assert loaded["totals"]["train_tokens"] == 1_000_000


def test_mark_done_tracks_upload_state():
    state = {"done": {}}
    mark_done(state, "cccc", {"train_tokens": 700}, uploaded=True)
    assert state["done"]["cccc"]["uploaded"] is True
    assert state["done"]["cccc"]["train_tokens"] == 700


def test_group_report_sums_only_finished_sources():
    meta = init_meta("t.json")
    add_source(meta, "wikimedia", make_result(train=700_000_000), [], [])
    add_source(meta, "pes2o", make_result(train=300_000_000), [], [])
    groups = group_report(meta)
    assert groups == {"reference": 700_000_000, "science": 300_000_000}


def test_group_shares_cover_the_whole_mix():
    assert sum(group_shares().values()) == pytest.approx(0.95, abs=0.001)  # 5% reserve
