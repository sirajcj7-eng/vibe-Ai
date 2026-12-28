import hashlib
import io
import json

import numpy as np
import pytest

from vibe.corpus import (
    StratumBudget, TokenShardWriter, collect_text, doc_key, encode_documents,
    is_val_doc, process_documents,
)
from vibe.data import TOKEN_DTYPE, TokenStream
from vibe.tokenizer import train_tokenizer

GOOD = "The quick brown fox jumps over the lazy dog. " * 20  # 900 characters
CC_BY = "Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/"
CC_BY_SA = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    corpus = d / "c.txt"
    corpus.write_text("\n".join([GOOD, "def f(x): return x + 1", "hello world 2026"] * 30),
                      encoding="utf-8")
    return train_tokenizer([corpus], vocab_size=300)


def make_doc(i, text=GOOD, **meta):
    m = {"license": CC_BY}
    m.update(meta)
    return {"id": f"doc-{i}", "text": text, "metadata": m}


def writers(tmp_path, shard_tokens=100_000):
    return (TokenShardWriter(tmp_path, "train", "src", shard_tokens),
            TokenShardWriter(tmp_path, "val", "src", shard_tokens))


def test_is_val_doc_is_deterministic_and_about_half_a_percent():
    keys = [f"id-{i}" for i in range(20_000)]
    flags = [is_val_doc(k) for k in keys]
    assert flags == [is_val_doc(k) for k in keys]
    assert 0.003 < sum(flags) / len(flags) < 0.007
    assert not any(is_val_doc(k, 0) for k in keys[:500])


def test_doc_key_fallbacks():
    assert doc_key({"id": "x"}) == "x"
    assert doc_key({"metadata": {"provenance": "file.json.gz:7"}}) == "file.json.gz:7"
    k = doc_key({"text": "abc"})
    assert k == hashlib.sha1(b"abc").hexdigest() == doc_key({"text": "abc"})


def test_budget_caps_and_exclusive_strata():
    b = StratumBudget(1000, caps={"A": 0.5})
    assert b.wants("A") and b.wants("B") and b.wants(None)
    b.add("A", 500)
    assert not b.wants("A") and b.wants("B") and not b.done
    b.add("B", 500)
    assert b.done and not b.wants("B")

    ex = StratumBudget(1000, caps={"Py": 0.6, "JS": 0.4}, exclusive=True)
    assert ex.wants("Py") and not ex.wants("Go") and not ex.wants(None)
    ex.add("Py", 600)
    ex.add("JS", 400)
    assert ex.done


def test_shard_writer_roundtrip(tmp_path):
    w = TokenShardWriter(tmp_path, "train", "src", shard_tokens=100)
    rng = np.random.default_rng(0)
    pieces = [rng.integers(0, 300, n).astype(TOKEN_DTYPE) for n in (30, 90, 5, 120, 7)]
    for p in pieces:
        w.add(p)
    names = w.close()
    assert w.total == 252 and len(names) == 3 and names[0] == "train/src_000.bin"
    stream = TokenStream([tmp_path / n for n in names])
    assert stream.total == 252
    assert np.array_equal(stream.read(0, 252), np.concatenate(pieces))


def test_shard_writer_empty_close(tmp_path):
    assert TokenShardWriter(tmp_path, "val", "src").close() == []


def test_encode_documents_appends_eos(tok):
    arrays = encode_documents(tok, ["hello world", ""])
    assert arrays[0][-1] == 0 and len(arrays[0]) > 1
    assert arrays[1].tolist() == [0]


def test_process_filters_and_stops_at_budget(tok, tmp_path):
    docs = [make_doc(0), make_doc(1, license="GPL-3.0"), make_doc(2, text="too short")]
    docs += [make_doc(i) for i in range(3, 20)]
    tw, vw = writers(tmp_path)
    budget = StratumBudget(1500)
    res = process_documents("news", docs, tok, budget, tw, vw, batch_chars=1, val_permille=0)
    assert res.drops["license"] == 1 and res.drops["short"] == 1
    assert res.reached_budget and res.train_tokens >= 1500
    assert res.docs_seen < len(docs)                  # stopped early
    assert tw.total == res.train_tokens and res.val_tokens == 0


def test_process_routes_validation_documents(tok, tmp_path):
    docs = [make_doc(i) for i in range(40)]
    tw, vw = writers(tmp_path)
    res = process_documents("news", docs, tok, StratumBudget(10**9), tw, vw,
                            val_permille=500)
    val_ids = {d["id"] for d in docs if is_val_doc(d["id"], 500)}
    assert 0 < len(val_ids) < 40
    assert res.docs_kept_val == len(val_ids)
    assert res.docs_kept_train == 40 - len(val_ids)
    assert res.val_bytes == len(val_ids) * len(GOOD.encode("utf-8"))
    assert vw.total == res.val_tokens and tw.total == res.train_tokens


def test_process_blocklist_drops_contaminated(tok, tmp_path):
    docs = [make_doc(i, text=GOOD.replace("fox", "FOX") if i % 2 == 0 else GOOD)
            for i in range(10)]
    tw, vw = writers(tmp_path)
    res = process_documents("news", docs, tok, StratumBudget(10**9), tw, vw,
                            blocklist=lambda t: "FOX" in t, val_permille=0)
    assert res.drops["contaminated"] == 5 and res.docs_kept_train == 5


def test_process_caps_a_dominant_stratum(tok, tmp_path):
    docs = []
    for i in range(30):
        site = "stackoverflow.com" if i % 2 == 0 else "diy.stackexchange.com"
        docs.append(make_doc(i, license=CC_BY_SA, site=site))
    tw, vw = writers(tmp_path)
    budget = StratumBudget(6000, caps={"stackoverflow.com": 0.35})
    res = process_documents("stackexchange", docs, tok, budget, tw, vw,
                            batch_chars=1, val_permille=0)
    doc_tokens = len(encode_documents(tok, [GOOD])[0])
    so = res.strata_tokens["stackoverflow.com"]
    assert so <= 0.35 * 6000 + doc_tokens
    assert res.drops["stratum_full"] > 0


def test_process_stops_reading_once_a_capped_stratum_is_full(tok, tmp_path):
    # shards hold one stratum each: once the cap is full, the rest of the
    # shard is waste and must not be scanned
    docs = [make_doc(i, license=CC_BY_SA, site="stackoverflow.com") for i in range(200)]
    tw, vw = writers(tmp_path)
    budget = StratumBudget(6000, caps={"stackoverflow.com": 0.35})  # ~2,100 tokens
    res = process_documents("stackexchange", docs, tok, budget, tw, vw,
                            batch_chars=1, val_permille=0)
    doc_tokens = len(encode_documents(tok, [GOOD])[0])
    assert res.train_tokens >= 2100 and res.train_tokens < 2100 + doc_tokens
    assert res.docs_seen < 30                    # a few documents, not all 200
    assert res.drops["stratum_full"] <= 1


def test_process_drops_unknown_strata_but_keeps_scanning(tok, tmp_path):
    # an exclusive budget drops documents of strata outside its caps, but a
    # mixed shard may hold wanted documents further in, so it scans on
    docs = [make_doc(i, license=CC_BY, language="Go") for i in range(5)]
    docs += [make_doc(100 + i, license=CC_BY, language="Python") for i in range(40)]
    tw, vw = writers(tmp_path)
    budget = StratumBudget(6000, caps={"Python": 0.6, "JavaScript": 0.4}, exclusive=True)
    res = process_documents("stackv2_edu", docs, tok, budget, tw, vw,
                            batch_chars=1, val_permille=0)
    assert res.drops["stratum_full"] >= 5        # every Go document dropped
    assert res.train_tokens >= 3600              # Python filled its share
    assert res.docs_seen < 45                    # stopped once Python was full


def test_process_stops_at_the_budget_even_without_strata(tok, tmp_path):
    docs = [make_doc(i) for i in range(50)]
    tw, vw = writers(tmp_path)
    res = process_documents("news", docs, tok, StratumBudget(1500), tw, vw,
                            batch_chars=1, val_permille=0)
    assert res.reached_budget and res.docs_seen < 20


def test_collect_text_filters_stops_and_skips_validation_documents():
    import io
    import json

    from vibe.corpus import collect_text

    non_val = [k for k in (f"n{i}" for i in range(1000)) if not is_val_doc(k)]
    val_id = next(f"v{i}" for i in range(100_000) if is_val_doc(f"v{i}"))

    def doc(i, **kw):
        d = make_doc(i, **kw)
        d["id"] = non_val[i]
        return d

    docs = [doc(0), doc(1, license="GPL-3.0"), doc(2, text="short"),
            {**doc(3), "id": val_id}, doc(4), doc(5), doc(6), doc(7)]
    out = io.StringIO()
    kept, chars, drops = collect_text("news", docs, 2000, out)
    lines = out.getvalue().splitlines()
    assert drops["license"] == 1 and drops["short"] == 1 and drops["val_holdout"] == 1
    assert kept == len(lines) == 3 and chars == 3 * len(GOOD)  # stops at 2,000 characters
    assert json.loads(lines[0])["text"] == GOOD


def test_process_stops_at_max_chars_and_ignores_dropped_documents(tok, tmp_path):
    docs = [make_doc(i) for i in range(4)]                  # 900 characters each
    tw, vw = writers(tmp_path)
    res = process_documents("news", docs, tok, StratumBudget(10**9), tw, vw,
                            max_chars=1800, val_permille=0)
    assert res.docs_seen == 2 and res.docs_kept_train == 2

    docs = [make_doc(i, text="too short") for i in range(20)] + [make_doc(i) for i in range(3)]
    tw, vw = writers(tmp_path)
    res = process_documents("news", docs, tok, StratumBudget(10**9), tw, vw,
                            max_chars=1800, val_permille=0)
    assert res.drops["short"] == 20      # filtered documents do not use up the quota
    assert res.docs_seen == 22 and res.docs_kept_train == 2