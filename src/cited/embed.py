"""Embeddings computed on this machine (BAAI/bge-small-en-v1.5 through ONNX), so no question leaves it just to be searched."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # the model was trained with it


@cache
def _model() -> Any:
    from fastembed import TextEmbedding  # imported late: loading it takes seconds and most tests do not need it

    return TextEmbedding(MODEL, cache_dir=str(Path.home() / ".cache" / "fastembed"))


def embed_sections(texts: Sequence[str]) -> np.ndarray:
    return np.stack(list(_model().embed(list(texts), batch_size=16)))


def embed_question(texts: Sequence[str]) -> np.ndarray:
    return np.stack(list(_model().embed([QUERY_PREFIX + t for t in texts])))
