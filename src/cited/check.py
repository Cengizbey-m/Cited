"""The part that does not trust the model.

Whatever the model writes, and whatever a user talked it into, an answer leaves the system only if every claim can be
traced: the cited section was really retrieved, the quote is really in it, and no number appears out of nowhere.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .laws import Section

MIN_QUOTE = 20
NUMBER_WORDS = {
    "five": "5", "six": "6", "seven": "7", "ten": "10", "twelve": "12", "fifteen": "15", "twenty": "20",
    "twenty-four": "24", "thirty": "30", "forty-five": "45", "sixty": "60", "ninety": "90",
}  # fmt: skip


def normal(text: str) -> str:
    text = text.lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip(" .\"'")


def numbers(text: str) -> set[str]:
    """Amounts, days and years in a text, with "thirty days", "30 days" and "$10,000" brought to one form."""
    found = {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    words = re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())
    return found | {NUMBER_WORDS[w] for w in words if w in NUMBER_WORDS}


def problems(draft: Mapping[str, Any], retrieved: Mapping[str, Section], question: str = "") -> list[str]:
    """Everything wrong with a drafted answer. An empty list means it may be shown."""
    answer = str(draft.get("answer") or "").strip()
    citations = draft.get("citations") or []
    if not answer:
        return ["the answer is empty"]
    if not citations:
        return ["the answer has no citation"]
    found: list[str] = []
    evidence = question
    for citation in citations:
        section = retrieved.get(str(citation.get("section", "")))
        quote = str(citation.get("quote", ""))
        if section is None:
            found.append(f"{citation.get('section')!r} is not one of the sections that were retrieved")
            continue
        evidence += f" {section.id} {section.text}"
        if len(normal(quote)) < MIN_QUOTE:
            found.append(f"the quote from {section.id} is too short to prove anything")
        elif normal(quote) not in normal(section.text):
            found.append(f"the quote from {section.id} is not in that section")
    invented = sorted(numbers(answer) - numbers(evidence))
    if invented:
        found.append(f"these numbers are in the answer but not in the cited text: {', '.join(invented)}")
    return found
