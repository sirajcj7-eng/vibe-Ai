"""End-to-end run of the corpus scripts against a small fake Common Pile.

No network: scripts/build_corpus.py, scripts/verify_corpus.py and
scripts/diag_wikimedia.py are executed as they would be on Kaggle, with
vibe.hfread pointed at a few hundred thousand in-memory tokens.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from vibe import hfread
from vibe.corpus import is_val_doc
from vibe.decontam import Blocklist
from vibe.sources import SOURCES
from vibe.tokenizer import EOS_TOKEN, load_tokenizer, train_tokenizer

ROOT = Path(__file__).resolve().parents[1]
SCALE = 1e-4          # about 475K tokens in total
N_SHARDS = 3
PER_SHARD = 600
CC_BY = "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"
SENTENCE = "The quick brown fox jumps over the lazy dog near the river bank at dawn. "
TEXT = SENTENCE * 8
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee").split()
CONTAMINATED = " ".join(WORDS * 5)
SITES = ["stackoverflow.com", "math.stackexchange.com", "superuser.com"]
LANGUAGES = ["Python", "JavaScript", "Go"]


class FakeDataset:
    def __init__(self, key: str, shards: list[list[dict]], opened: dict) -> None:
        self.key, self.shards, self.opened = key, shards, opened


def fake_rows(source: str) -> list[list[dict]]:
    """N_SHARDS shards for one source; document 1 of every shard is held out
    for validation and document 2 is on the blocklist."""
    val_id = next(f"val-{i}" for i in range(100_000) if is_val_doc(f"val-{i}"))
    shards = []
    for s in range(N_SHARDS):
        rows = []
        for i in range(PER_SHARD):
            meta = {"oa_license": CC_BY} if source == "pes2o" else {"license": CC_BY}
            if source == "wikimedia":
                meta.update(wiki="wikipedia.com", namespace="0")
            if source == "stackexchange":
                meta["site"] = SITES[s]
            if source == "stackv2_edu":
                meta.update(language=LANGUAGES[s], is_generated=False, is_vendor=False)
            rows.append({"id": val_id if i == 1 else f"{source}-{s}-{i}",
                         "text": CONTAMINATED if i == 2 else TEXT, "metadata": meta})
        shards.append(rows)
    return shards


def install_fake_hub(monkeypatch) -> dict[str, int]:
    """Point vibe.hfread at the fake rows. Returns the per-source count of
    shard opens (how many shards each source actually read from)."""
    rows = {s.key: fake_rows(s.key) for s in SOURCES}
    opened: dict[str, int] = {}

    def open_dataset(repo, revision):
        key = repo.split("/")[-1].removesuffix("_filtered")
        return FakeDataset(key, rows[key], opened), N_SHARDS

    def iter_shard(ds: FakeDataset, n_shards, index):
        ds.opened[ds.key] = ds.opened.get(ds.key, 0) + 1
        return iter(ds.shards[index])

    def probe_strata(ds, source_key, n_shards, probe_docs=5):
        if source_key == "stackexchange":
            return {site: [i] for i, site in enumerate(SITES)}, [], []
        if source_key == "stackv2_edu":
            return {lang: [i] for i, lang in enumerate(LANGUAGES)}, [], []
        return {}, [], []

    monkeypatch.setattr(hfread, "open_dataset", open_dataset)
    monkeypatch.setattr(hfread, "iter_shard", iter_shard)
    monkeypatch.setattr(hfread, "probe_strata", probe_strata)
    return opened


def run(script: str, argv: list[str]) -> int:
    """Execute a script the way `python scripts/<name>` does; return its exit
    code (SystemExit with a message counts as 1, as it does for Python)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", [script, *argv])
        try:
            runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
        except SystemExit as e:
            return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


@pytest.fixture(scope="module")
def tok_path(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("tok")
    corpus = d / "c.txt"
    corpus.write_text("\n".join([TEXT, CONTAMINATED, "def f(x): return x + 1"] * 20),
                      encoding="utf-8")
    out = d / "tiny.json"
    train_tokenizer([corpus], 300, out)
    return out


def tokens_on_disk(root: Path, names: list[str]) -> int:
    return sum((root / n).stat().st_size for n in names) // 2


def test_pilot_build_then_verify(tmp_path, monkeypatch, tok_path):
    opened = install_fake_hub(monkeypatch)
    root = tmp_path / "corpus_pilot"
    blocklist = tmp_path / "eval13.npy"
    Blocklist.build([CONTAMINATED]).save(blocklist)

    code = run("build_corpus.py", ["--pilot", "--scale", str(SCALE), "--root", str(root),
                                   "--tokenizer", str(tok_path), "--blocklist", str(blocklist),
                                   "--report", str(tmp_path / "pilot.json")])
    assert code == 0

    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    state = json.loads((root / "build_state.json").read_text(encoding="utf-8"))

    # every source was built and nothing claims to be uploaded. This fake
    # text is denser than the 3.6 bytes/token the read plan assumes, so a
    # plain source fills its budget inside its first shard and stops there;
    # the stratified sources need every shard.
    assert set(state["done"]) == {s.key for s in SOURCES}
    assert all(state["done"][s.key]["train_tokens"] > 0 for s in SOURCES)
    assert all(not state["done"][s.key]["uploaded"] for s in SOURCES)
    assert all(1 <= opened[s.key] <= N_SHARDS for s in SOURCES)
    assert opened["cccc"] == 1                                   # budget met in one shard
    assert opened["stackexchange"] == N_SHARDS                   # every site is needed
    assert opened["stackv2_edu"] == N_SHARDS                     # one shard per language

    # the bookkeeping is exactly what is on disk
    assert meta["totals"]["train_tokens"] == tokens_on_disk(root, meta["train"]["shards"])
    assert meta["totals"]["val_tokens"] == tokens_on_disk(root, meta["val"]["shards"])
    assert meta["totals"]["val_tokens"] > 0
    assert meta["val"]["tokens"] == meta["totals"]["val_tokens"]
    assert meta["val"]["bytes"] > 0

    # decontamination: every shard that was read gave up its blocked document
    for src in SOURCES:
        assert meta["sources"][src.key]["drops"]["contaminated"] == opened[src.key]

    # each shard is read only up to its share of the read plan: 378,000
    # characters for stackexchange, so at most 689 documents in total
    assert meta["sources"]["stackexchange"]["docs_seen"] <= 689

    # stratum caps: Stack Overflow at most 35%, code in the planned proportions
    exchange = meta["sources"]["stackexchange"]["train_tokens_by_stratum"]
    total = sum(exchange.values())
    assert exchange["stackoverflow.com"] <= 0.35 * total + 1000      # at most one document over
    assert set(exchange) == set(SITES)
    code_shares = meta["sources"]["stackv2_edu"]["train_tokens_by_stratum"]
    assert set(code_shares) == set(LANGUAGES)
    assert code_shares["Python"] > code_shares["JavaScript"] > code_shares["Go"]
    for src in SOURCES:                      # every budget was met, overshooting by
        got = meta["sources"][src.key]["train_tokens"]   # less than one document
        assert 1.0 <= got / meta["sources"][src.key]["target_tokens"] < 1.3

    # every shard holds vocabulary ids only, and documents end with EOS
    tok = load_tokenizer(tok_path)
    eos = tok.token_to_id(EOS_TOKEN)
    for name in meta["train"]["shards"][:6]:
        arr = np.fromfile(root / name, dtype="<u2")
        assert arr.max() < tok.get_vocab_size() and (arr == eos).sum() >= 3

    report = json.loads((tmp_path / "pilot.json").read_text(encoding="utf-8"))
    assert report["scale"] == SCALE and set(report["sources"]) == set(state["done"])
    assert set(report["seconds_per_million_tokens"]) == set(state["done"])

    code = run("verify_corpus.py", ["--root", str(root), "--scale", str(SCALE),
                                    "--tokenizer", str(tok_path), "--seq-len", "32",
                                    "--batch-size", "2", "--dry-run-batches", "2",
                                    "--out", str(tmp_path / "verify.json")])
    checks = {c["name"]: c["ok"] for c in
              json.loads((tmp_path / "verify.json").read_text(encoding="utf-8"))["checks"]}
    for name in ("all 21 sources present", "train total matches the sum over sources",
                 "val total matches the sum over sources",
                 "val byte count present (bits-per-byte denominator)",
                 "all train shards exist on disk", "all val shards exist on disk",
                 "train total matches the shard files", "val total matches the shard files",
                 "train stream size matches meta", "val stream size matches meta",
                 "validation batches readable",
                 "PackedLoader yields inputs and shifted targets",
                 "tokens per byte in a sane range"):
        assert checks[name], name
    assert all(ok for name, ok in checks.items() if name.startswith("group "))
    assert all(ok for name, ok in checks.items() if name.startswith("shard "))
    assert (code == 0) == all(checks.values())   # the exit code mirrors the checks


def test_full_build_is_resumable_and_idempotent(tmp_path, monkeypatch, tok_path):
    install_fake_hub(monkeypatch)
    root = tmp_path / "corpus"
    blocklist = tmp_path / "eval13.npy"
    Blocklist.build([CONTAMINATED]).save(blocklist)
    common = ["--root", str(root), "--tokenizer", str(tok_path), "--blocklist", str(blocklist)]

    assert run("build_corpus.py", ["--sources", "cccc,pes2o", *common]) == 0
    state = json.loads((root / "build_state.json").read_text(encoding="utf-8"))
    assert set(state["done"]) == {"cccc", "pes2o"}

    # nothing is marked uploaded yet, so the same sources are rebuilt; the
    # bookkeeping must replace, not add to, the earlier numbers
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    first = meta["totals"]["train_tokens"]
    assert run("build_corpus.py", ["--sources", "cccc,pes2o", *common]) == 0
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["sources"]) == {"cccc", "pes2o"}
    assert meta["totals"]["train_tokens"] == first
    assert meta["totals"]["train_tokens"] == tokens_on_disk(root, meta["train"]["shards"])

    # full-scale targets are the real ones: foodista is capped at half its
    # estimated availability (0.02B x 0.5, not its 12.5M nominal share) and
    # the difference rolls over to its group; the fake shards simply run out
    assert run("build_corpus.py", ["--sources", "foodista", *common]) == 0
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    assert meta["sources"]["foodista"]["target_tokens"] == 10_000_000
    assert meta["sources"]["foodista"]["train_tokens"] < 10_000_000
    assert "foodista" in json.loads((root / "build_state.json").read_text(encoding="utf-8"))["done"]


def test_upload_needs_a_repo_and_the_pilot_never_uploads(tmp_path, tok_path):
    blocklist = tmp_path / "eval13.npy"
    Blocklist.build([CONTAMINATED]).save(blocklist)
    base = ["--tokenizer", str(tok_path), "--blocklist", str(blocklist),
            "--root", str(tmp_path / "x")]
    assert run("build_corpus.py", ["--upload", *base]) == 2            # argparse error
    assert run("build_corpus.py", ["--pilot", "--upload", "--hf-repo", "a/b", *base]) == 2
    assert run("build_corpus.py", ["--pull", *base]) == 2
    assert not (tmp_path / "x").exists()


def test_a_missing_blocklist_stops_the_real_build_but_not_the_pilot(tmp_path, monkeypatch, tok_path):
    install_fake_hub(monkeypatch)
    base = ["--tokenizer", str(tok_path), "--blocklist", str(tmp_path / "none.npy"),
            "--sources", "news"]
    leaked = ROOT / "results" / "pilot-build-report.json"
    before = leaked.stat().st_mtime if leaked.exists() else None
    assert run("build_corpus.py", ["--root", str(tmp_path / "full"), *base]) != 0
    assert not (tmp_path / "full" / "meta.json").exists()
    assert run("build_corpus.py", ["--root", str(tmp_path / "pilot"), "--pilot", *base,
                                   "--report", str(tmp_path / "pilot.json")]) == 0
    # the repo's real pilot report (if present) must be untouched by the test
    assert (leaked.stat().st_mtime if leaked.exists() else None) == before


def test_wikimedia_diagnostic_saves_its_numbers(tmp_path, monkeypatch):
    install_fake_hub(monkeypatch)
    out = tmp_path / "diag.json"
    assert run("diag_wikimedia.py", ["--shards", "1", "--bin", "200", "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["shards"][0]["docs"] == PER_SHARD
    assert report["shards"][0]["kept"] == PER_SHARD           # every fake document passes
    assert report["usable_mb_per_shard"] > 0 and report["estimated_tokens_b"] > 0
