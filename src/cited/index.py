"""Search over the sections: embeddings, BM25, or both merged with reciprocal rank fusion.

Embeddings alone are the default because that is what the evaluation set says: people do not ask in statute wording, and
on their questions keyword search pulled the fused ranking down (see data/results.json). BM25 stays for exact phrases and
for running without the embedding model. Section vectors are stored on disk and keyed by a hash of the text, so a changed
section is embedded again and the rest is reused.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .laws import Section

Mode = Literal["bm25", "vector", "hybrid"]
Embed = Callable[[Sequence[str]], np.ndarray]

STOP = frozenset(
    """a an and are as at be been but by can do does for from had has have how i if in into is it its may me my
    must of on or our shall should so than that the their them then there these they this those to under up us
    was we what when where which who whom whose why will with would you your""".split()  # noqa: SIM905  # sixty quoted words would be harder to read
)
K1, B = 1.5, 0.75
RRF_K = 60


def tokens(text: str) -> list[str]:
    """Lower-case words without stop words, with plural and verb endings cut so "reports" meets "reporting"."""
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())
    return [_stem(w) for w in words if w not in STOP]


def _stem(word: str) -> str:
    for ending in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[: -len(ending)]
    return word


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Hit:
    section: Section
    score: float


class Index:
    def __init__(self, sections: Sequence[Section], vectors: np.ndarray | None = None, embed: Embed | None = None):
        if vectors is not None and len(vectors) != len(sections):
            raise ValueError("one vector per section is required")
        self.sections = list(sections)
        self.by_id = {s.id: s for s in self.sections}
        self._vectors = _unit(vectors) if vectors is not None else None
        self._embed = embed
        docs = [Counter(tokens(s.searchable)) for s in self.sections]
        self._lengths = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        self._average = float(self._lengths.mean()) if docs else 1.0
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for word, count in doc.items():
                self._postings.setdefault(word, []).append((i, count))

    def bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.sections), dtype=np.float32)
        total = len(self.sections)
        for word in set(tokens(query)):
            postings = self._postings.get(word, [])
            idf = math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, count in postings:
                norm = K1 * (1 - B + B * float(self._lengths[i]) / self._average)
                scores[i] += idf * count * (K1 + 1) / (count + norm)
        return scores

    def similarity(self, query: str) -> np.ndarray:
        if self._vectors is None or self._embed is None:
            raise RuntimeError("vector search needs section vectors and an embedding function")
        return self._vectors @ _unit(self._embed([query]))[0]

    def search(self, query: str, k: int = 6, mode: Mode = "vector", act: str | None = None) -> list[Hit]:
        if not self.sections or not query.strip():
            return []
        if self._vectors is None or self._embed is None:
            mode = "bm25"  # still useful without the embedding model
        if mode == "bm25":
            scores = self.bm25(query)
        elif mode == "vector":
            scores = self.similarity(query)
        else:
            scores = _fuse(self.bm25(query), self.similarity(query))
        if act:
            scores = np.where([s.act == act for s in self.sections], scores, -np.inf)
        best = np.argsort(-scores, kind="stable")[:k]
        floor = 0.0 if mode == "bm25" else -np.inf
        return [Hit(self.sections[i], float(scores[i])) for i in best if scores[i] > floor]


def _unit(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


def _fuse(*rankings: np.ndarray) -> np.ndarray:
    fused = np.zeros(len(rankings[0]), dtype=np.float32)
    for scores in rankings:
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty(len(order), dtype=np.float32)
        ranks[order] = np.arange(1, len(order) + 1)
        fused += 1.0 / (RRF_K + ranks)
    return fused


def fuse_hits(rankings: Sequence[Sequence[Hit]]) -> list[Hit]:
    """Merge the results of several searches for the same question; a section found by more than one moves up."""
    scores: dict[str, float] = {}
    sections: dict[str, Section] = {}
    for hits in rankings:
        for rank, hit in enumerate(hits, start=1):
            sections[hit.section.id] = hit.section
            scores[hit.section.id] = scores.get(hit.section.id, 0.0) + 1.0 / (RRF_K + rank)
    return [Hit(sections[i], scores[i]) for i in sorted(scores, key=lambda i: -scores[i])]


class VectorStore:
    """Vectors on disk, keyed by text hash."""

    def __init__(self, path: Path):
        self.path = path
        self._known: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path) as saved:
                self._known = dict(zip(saved["keys"].tolist(), saved["vectors"], strict=True))

    def get(self, texts: Sequence[str], embed: Embed | None = None, batch: int = 32) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if text_key(t) not in self._known]
        if missing:
            if embed is None:
                raise KeyError(f"{len(missing)} texts have no stored vector and the embedding model is not available")
            for start in range(0, len(missing), batch):
                part = missing[start : start + batch]
                for text, vector in zip(part, embed(part), strict=True):
                    self._known[text_key(text)] = np.asarray(vector, dtype=np.float16)
            self.save()
        return np.stack([self._known[text_key(t)] for t in texts]).astype(np.float32)

    def keep_only(self, texts: Sequence[str]) -> None:
        """Forget the vectors of sections that are no longer in the law."""
        wanted = {text_key(t) for t in texts}
        self._known = {key: vector for key, vector in self._known.items() if key in wanted}
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._known)
        np.savez_compressed(self.path, keys=np.array(keys), vectors=np.stack([self._known[k] for k in keys]))
