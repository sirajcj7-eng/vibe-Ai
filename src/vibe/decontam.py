"""13-gram decontamination blocklist (doc 008, Phase 7b).

Every eval-set document is normalized, split into words, and each
13-word window is hashed to a uint64. A training document is dropped if
any of its 13-gram hashes appears in the blocklist. The blocklist is a
sorted uint64 array, so membership is a binary search.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import numpy as np

NGRAM = 13
_NON_WORD = re.compile(r"[^0-9a-z]+")


def normalize_words(text: str) -> list[str]:
    """Lowercase NFC words; punctuation and digits are kept, other characters removed."""
    text = text.replace("\r\n", " ").replace("\n", " ").lower()
    return [w for w in _NON_WORD.split(text) if w]


def _hash_window(words: list[str]) -> np.ndarray:
    digests = [hashlib.blake2b(" ".join(words[i:i + NGRAM]).encode("utf-8"),
                               digest_size=8).digest() for i in range(len(words) - NGRAM + 1)]
    return np.frombuffer(b"".join(digests), dtype=">u8").astype(np.uint64)


def ngram_hashes(text: str, n: int = NGRAM) -> np.ndarray:
    """uint64 hash for every n-word window; empty array for short texts."""
    words = normalize_words(text)
    if len(words) < n:
        return np.empty(0, dtype=np.uint64)
    return _hash_window(words)


class Blocklist:
    """Sorted set of n-gram hashes; `contains` is a binary search per query."""

    def __init__(self, hashes: np.ndarray) -> None:
        self.hashes = np.unique(np.asarray(hashes, dtype=np.uint64))  # sorted

    @classmethod
    def build(cls, texts: Iterable[str], n: int = NGRAM) -> "Blocklist":
        parts = [h for h in (ngram_hashes(t, n) for t in texts) if len(h)]
        return cls(np.concatenate(parts) if parts else np.empty(0, dtype=np.uint64))

    def contains(self, text: str) -> bool:
        h = ngram_hashes(text)
        if not len(h) or not len(self.hashes):
            return False
        idx = np.searchsorted(self.hashes, h)
        idx_clipped = np.minimum(idx, len(self.hashes) - 1)
        return bool((self.hashes[idx_clipped] == h).any())

    def __call__(self, text: str) -> bool:
        """So a Blocklist can be used wherever a document predicate is expected."""
        return self.contains(text)

    def save(self, path: str | Path) -> int:
        """Write as a .npy file (exactly at `path`) and return the size."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            np.save(f, self.hashes)
        return len(self.hashes)

    @classmethod
    def load(cls, path: str | Path) -> "Blocklist":
        return cls(np.load(Path(path)))
