from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from cited.index import Index
from cited.laws import Section

SECTIONS = [
    Section(
        "PIPEDA s. 10.1(1)", "PIPEDA", "10.1", "Report to Commissioner", "Breaches of Security Safeguards",
        "An organization shall report to the Commissioner any breach of security safeguards involving personal information "
        "under its control if it is reasonable in the circumstances to believe that the breach creates a real risk of "
        "significant harm to an individual.",
    ),
    Section(
        "PIPEDA s. 8(3)", "PIPEDA", "8", "Time limit", "Protection of Personal Information",
        "An organization shall respond to a request with due diligence and in any case not later than thirty days after "
        "receipt of the request.",
    ),
    Section(
        "PCMLTFA s. 7", "PCMLTFA", "7", "Transactions if reasonable grounds to suspect", "Record Keeping",
        "Every person or entity referred to in section 5 shall report to the Centre every financial transaction that occurs "
        "in the course of their activities and in respect of which there are reasonable grounds to suspect money laundering.",
    ),
    Section(
        "PCMLTFA s. 8", "PCMLTFA", "8", "No disclosure of reports", "Record Keeping",
        "No person or entity shall disclose that they have made, are making or will make a report under section 7.",
    ),
]  # fmt: skip


class ScriptedModel:
    """Stands in for the language model: gives the prepared replies in order and remembers what it was asked."""

    def __init__(self, *replies: dict[str, Any] | Exception):
        self.replies = list(replies)
        self.asked: list[tuple[str, str]] = []
        self.variants: list[tuple[str | None, str | None]] = []

    def variant(self, api_key: str | None = None, chat_model: str | None = None) -> ScriptedModel:
        self.variants.append((api_key, chat_model))
        return self

    def json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.asked.append((system, user))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def plan(*searches: str, in_scope: bool = True) -> dict[str, Any]:
    return {"in_scope": in_scope, "searches": list(searches)}


def draft(answer: str, *citations: tuple[str, str], answerable: bool = True) -> dict[str, Any]:
    return {"answerable": answerable, "answer": answer, "citations": [{"section": s, "quote": q} for s, q in citations]}


GOOD = draft(
    "An organization has to answer within 30 days of receiving the request.",
    ("PIPEDA s. 8(3)", "not later than thirty days after receipt of the request"),
)


def word_vectors(texts: Any) -> np.ndarray:
    """A tiny, predictable embedding: one dimension per topic word."""
    words = ["breach", "days", "suspect", "disclose"]
    return np.array([[text.lower().count(w) + 0.01 for w in words] for text in texts], dtype=np.float32)


@pytest.fixture
def index() -> Index:
    return Index(SECTIONS, word_vectors([s.text for s in SECTIONS]), word_vectors)
