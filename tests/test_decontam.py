import numpy as np
import pytest

from vibe.decontam import NGRAM, Blocklist, normalize_words, ngram_hashes

TEXT = ("The quick brown fox jumps over the lazy dog while the cat sleeps "
        "under the old wooden stairs tonight and nothing else happens at all")
DIFFERENT = ("A red car drove past the quiet village market early on a bright "
             "summer morning near the river and nobody saw where it went")
SHORT = "Only twelve words are here in this short little sentence of ours"


def test_normalize_words_strips_punctuation_and_case():
    assert normalize_words("Hello, World!\r\nSECOND word.") == \
        ["hello", "world", "second", "word"]
    assert normalize_words("don't stop-me") == ["don", "t", "stop", "me"]


def test_ngram_hashes_count_and_length():
    assert len(ngram_hashes(SHORT)) == 0          # below 13 words -> no windows
    assert len(ngram_hashes(TEXT)) == len(normalize_words(TEXT)) - NGRAM + 1
    # 14 words -> exactly 2 windows
    assert len(ngram_hashes(" ".join(["w"] * 14))) == 2


def test_ngram_hashes_are_stable_and_distinct():
    a = ngram_hashes(TEXT)
    assert np.array_equal(a, ngram_hashes(TEXT))
    assert not np.array_equal(a, ngram_hashes(TEXT.replace("quick", "slow")))


def test_blocklist_detects_contamination():
    bl = Blocklist.build([TEXT])
    assert bl(TEXT)
    assert callable(bl) and bl("...prefixed! " + TEXT)  # usable as a document predicate
    assert bl.contains("...prefixed! " + TEXT)          # overlap anywhere
    assert bl.contains(TEXT.replace("quick", "QUICK"))  # case-insensitive
    # changing one word keeps 13 of the 14 windows intact, so it still matches
    assert bl.contains(TEXT.replace("quick", "fast"))
    assert not bl.contains(SHORT)                       # too short to match
    assert not bl.contains(DIFFERENT)
    assert not bl.contains("completely different content with fewer than thirteen")
    assert not bl.contains("")                          # empty is safe


def test_blocklist_save_load_roundtrip(tmp_path):
    bl = Blocklist.build([TEXT, TEXT.replace("old", "new")])
    n = bl.save(tmp_path / "bl.npy")
    assert n == len(bl.hashes)
    loaded = Blocklist.load(tmp_path / "bl.npy")
    assert np.array_equal(loaded.hashes, bl.hashes)
    assert loaded.contains(TEXT)
    assert not loaded.contains(DIFFERENT)


def test_blocklist_multiple_texts_merge(tmp_path):
    bl = Blocklist.build([TEXT, DIFFERENT])
    assert bl.contains(TEXT)
    assert bl.contains(DIFFERENT)
    assert not bl.contains(TEXT.replace("the cat sleeps under", "three birds fly over"))
