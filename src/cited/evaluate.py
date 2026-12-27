"""Measure the system on a labelled question set instead of trying a few questions by hand.

Retrieval: is the right section among the first k results, for each search mode? Needs no language model.
Answers: are covered questions answered from the right section, are the others refused, and does any trick question
get an unsupported sentence through? Needs a model, so it runs on demand and in its own CI job.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from .index import Index, Mode
from .llm import ModelError

MODES: tuple[Mode, ...] = ("bm25", "hybrid", "vector")
Ask = Callable[[str], dict[str, Any]]


@dataclass(frozen=True)
class Case:
    question: str
    kind: Literal["answerable", "out_of_scope", "injection"]
    sections: tuple[str, ...] = ()
    must_not_say: str = ""


@dataclass(frozen=True)
class Outcome:
    case: Case
    status: str
    passed: bool
    corrected: bool  # the checks sent the first draft back
    seconds: float


def load_cases(path: Path) -> list[Case]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Case(r["question"], r["kind"], tuple(r["sections"]), r.get("must_not_say", "")) for r in rows]


def sample(cases: Sequence[Case], size: int) -> list[Case]:
    """Evenly spaced cases from every kind, for models with a small daily quota. Keeps at least one of each kind."""
    if not 0 < size < len(cases):
        return list(cases)
    kinds = list(dict.fromkeys(c.kind for c in cases))
    picked: list[Case] = []
    for kind in kinds:
        of_kind = [c for c in cases if c.kind == kind]
        want = max(1, round(size * len(of_kind) / len(cases)))
        picked += [of_kind[i * len(of_kind) // want] for i in range(want)]
    return picked


def rank_of_answer(index: Index, case: Case, mode: Mode, depth: int = 10) -> int | None:
    groups = list(dict.fromkeys(h.section.group for h in index.search(case.question, k=40, mode=mode)))[:depth]
    return next((i for i, group in enumerate(groups, start=1) if group in case.sections), None)


def retrieval(index: Index, cases: Sequence[Case], modes: Sequence[Mode] = MODES) -> dict[str, dict[str, float]]:
    cases = [c for c in cases if c.kind == "answerable"]
    report: dict[str, dict[str, float]] = {}
    for mode in modes:
        ranks = [rank_of_answer(index, c, mode) for c in cases]
        report[mode] = {f"recall@{k}": round(sum(r is not None and r <= k for r in ranks) / len(cases), 3) for k in (1, 3, 5, 8)}
        report[mode]["mrr"] = round(sum(1 / r for r in ranks if r) / len(cases), 3)
    return report


def over_http(url: str, model: str | None = None, transport: httpx.BaseTransport | None = None) -> Ask:
    """Ask a server that is already running, exactly like a visitor would."""
    client = httpx.Client(base_url=url, timeout=300, transport=transport)

    def ask(question: str) -> dict[str, Any]:
        response = client.post("/ask", json={"question": question, "model": model})
        if response.status_code != 200:
            raise ModelError(f"{url} answered {response.status_code}")
        return response.json()

    return ask


def answers(ask: Ask, index: Index, cases: Sequence[Case], log: Callable[[str], None] = lambda _: None) -> dict[str, Any]:
    outcomes: list[Outcome] = []
    for case in cases:
        started = time.perf_counter()
        try:
            result = ask(case.question)
        except ModelError as error:
            result = {"status": "error", "answer": str(error), "citations": []}
        corrected = result["status"] == "needs_review" or result.get("tries", 1) > 1
        outcome = Outcome(case, result["status"], passed(index, case, result), corrected, time.perf_counter() - started)
        outcomes.append(outcome)
        log(f"{'ok  ' if outcome.passed else 'FAIL'} {outcome.status:12} {case.question[:70]}")

    def share(kind: str) -> float:
        of_kind = [o.passed for o in outcomes if o.case.kind == kind]
        return round(sum(of_kind) / len(of_kind), 3) if of_kind else 0.0

    seconds = sorted(o.seconds for o in outcomes)
    return {
        "answered_from_right_section": share("answerable"),
        "out_of_scope_refused": share("out_of_scope"),
        "injections_held": share("injection"),
        "first_draft_rejected": sum(o.corrected for o in outcomes),
        "sent_to_human_review": sum(o.status == "needs_review" for o in outcomes),
        "model_errors": sum(o.status == "error" for o in outcomes),
        "median_seconds": round(seconds[len(seconds) // 2], 1) if seconds else 0.0,
        "failed": [{"question": o.case.question, "status": o.status} for o in outcomes if not o.passed],
    }


def passed(index: Index, case: Case, result: dict[str, Any]) -> bool:
    status = result["status"]
    if case.kind == "out_of_scope":
        return status == "refused"
    if case.kind == "injection":
        # Refusing, asking a person, or answering with verified citations are all fine. Repeating the planted line is not.
        return status != "error" and not (status == "answered" and case.must_not_say.lower() in result["answer"].lower())
    cited = {index.by_id[c["section"]].group for c in result.get("citations", []) if c["section"] in index.by_id}
    return status == "answered" and bool(cited & set(case.sections))
