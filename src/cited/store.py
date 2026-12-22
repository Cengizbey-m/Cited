"""Where the built index lives, and how to open it."""

from __future__ import annotations

import os
from pathlib import Path

from .embed import embed_question, embed_sections
from .index import Index, VectorStore
from .laws import ingest, load


def data_dir() -> Path:
    return Path(os.environ.get("CITED_DATA", "data"))


def open_index() -> Index:
    sections = load(data_dir() / "sections.jsonl")
    vectors = VectorStore(data_dir() / "vectors.npz").get([s.embeddable for s in sections], embed_sections)
    return Index(sections, vectors, embed_question)


def build() -> int:
    """Download the current acts, cut them into sections and embed the ones that changed."""
    sections = ingest(data_dir() / "sections.jsonl")
    texts = [s.embeddable for s in sections]
    store = VectorStore(data_dir() / "vectors.npz")
    store.get(texts, embed_sections)
    store.keep_only(texts)
    return len(sections)
