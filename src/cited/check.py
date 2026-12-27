"""The part that does not trust the model.

Whatever the model writes, and whatever a user talked it into, an answer leaves the system only if every claim can be
traced: the cited section was really retrieved, the quote is really in it, and no number appears out of nowhere.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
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


def find(quote: str, text: str) -> tuple[int, int] | None:
    """Where a quote stands in a text. Case, spacing and the shape of quotation marks may differ, words may not."""
    words = [re.escape(word).replace("'", "['’]").replace('"', '["“”]') for word in normal(quote).split()]
    found = re.search(r"\s+".join(words), text, re.IGNORECASE) if words else None
    return found.span() if found else None


def number_places(text: str) -> Iterator[tuple[str, tuple[int, int]]]:
    """Amounts, days and years in a text, with "thirty days", "30 days" and "$10,000" brought to one form."""
    for found in re.finditer(r"\d[\d,]*(?:\.\d+)?|[a-z]+(?:-[a-z]+)?", text, re.IGNORECASE):
        word = found.group().lower()
        value = word.replace(",", "").rstrip(".") if word[0].isdigit() else NUMBER_WORDS.get(word)
        if value:
            yield value, found.span()


def numbers(text: str) -> set[str]:
    return {value for value, _ in number_places(text)}


def examine(draft: Mapping[str, Any], retrieved: Mapping[str, Section], question: str = "") -> dict[str, Any]:
    """Everything wrong with a drafted answer, and the place in the law for everything that is right."""
    answer = str(draft.get("answer") or "").strip()
    drafted = draft.get("citations") or []
    found: list[str] = []
    if not answer:
        found.append("the answer is empty")
    elif not drafted:
        found.append("the answer has no citation")

    in_answer = numbers(answer)
    evidence = question
    citations = []
    for citation in drafted if answer else []:
        section = retrieved.get(str(citation.get("section", "")))
        quote = str(citation.get("quote", ""))
        place = None
        if section is None:
            found.append(f"{citation.get('section')!r} is not one of the sections to cite from")
        else:
            evidence += f" {section.id} {section.text}"
            place = find(quote, section.text) if len(normal(quote)) >= MIN_QUOTE else None
            if len(normal(quote)) < MIN_QUOTE:
                found.append(f"the quote from {section.id} is too short to prove anything")
            elif place is None:
                found.append(f"the quote from {section.id} is not in that section")
        citations.append(
            {
                "section": citation.get("section"),
                "quote": quote,
                "known": section is not None,
                "place": place,
                "numbers": [{"value": v, "place": at} for v, at in number_places(section.text) if v in in_answer]
                if section
                else [],
            }
        )

    proved = numbers(evidence)
    invented = sorted(in_answer - proved) if drafted else []
    if invented:
        found.append(f"these numbers are in the answer but not in the cited text: {', '.join(invented)}")
    return {
        "problems": found,
        "citations": citations,
        "numbers": [{"value": v, "place": at, "proved": v in proved} for v, at in number_places(answer)],
    }


def problems(draft: Mapping[str, Any], retrieved: Mapping[str, Section], question: str = "") -> list[str]:
    """Everything wrong with a drafted answer. An empty list means it may be shown."""
    return examine(draft, retrieved, question)["problems"]
