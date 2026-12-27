from dataclasses import replace

import pytest

from cited.check import examine, numbers, problems
from conftest import GOOD, SECTIONS, draft

RETRIEVED = {s.id: s for s in SECTIONS}


def test_a_traceable_answer_passes() -> None:
    assert problems(GOOD, RETRIEVED) == []


def test_line_breaks_case_and_curly_quotes_do_not_matter() -> None:
    answer = draft("Answer within thirty days.", ("PIPEDA s. 8(3)", "“Not later than\n thirty days after receipt”"))
    assert problems(answer, RETRIEVED) == []


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (draft("", ("PIPEDA s. 8(3)", "not later than thirty days")), "empty"),
        (draft("Within 30 days."), "no citation"),
        (draft("Consent is optional.", ("PIPEDA s. 999", "consent is optional in every case")), "not one of the sections"),
        (draft("Within 30 days.", ("PIPEDA s. 8(3)", "thirty days")), "too short"),
        (draft("Within 30 days.", ("PIPEDA s. 8(3)", "no later than thirty business days")), "not in that section"),
        (draft("Within 45 days.", ("PIPEDA s. 8(3)", "not later than thirty days after receipt")), "45"),
    ],
)
def test_an_answer_that_cannot_be_traced_is_stopped(answer: dict, expected: str) -> None:
    assert expected in " ".join(problems(answer, RETRIEVED))


def test_a_number_the_user_typed_may_be_repeated() -> None:
    answer = draft("Your 12 customers can ask, and you have thirty days.", ("PIPEDA s. 8(3)", "not later than thirty days after"))
    assert problems(answer, RETRIEVED, question="12 customers asked for their data") == []


def test_numbers_are_compared_in_one_form() -> None:
    assert numbers("$10,000 within thirty days, or 24 hours") == {"10000", "30", "24"}
    assert numbers("twenty-four hours") == {"24"}


def test_the_report_shows_where_the_proof_stands() -> None:
    report = examine(GOOD, RETRIEVED)
    [cited] = report["citations"]
    [number] = report["numbers"]
    law = RETRIEVED["PIPEDA s. 8(3)"].text
    assert law[slice(*cited["place"])] == "not later than thirty days after receipt of the request"
    assert [(n["value"], law[slice(*n["place"])]) for n in cited["numbers"]] == [("30", "thirty")]
    assert GOOD["answer"][slice(*number["place"])] == "30"
    assert (cited["known"], number["proved"], report["problems"]) == (True, True, [])


def test_the_report_marks_what_is_made_up() -> None:
    answer = draft("Within 45 days.", ("PIPEDA s. 8(3)", "not later than forty-five days after receipt"), ("PIPEDA s. 999", "x"))
    report = examine(answer, RETRIEVED)
    assert [(c["known"], c["place"]) for c in report["citations"]] == [(True, None), (False, None)]
    assert [(n["value"], n["proved"]) for n in report["numbers"]] == [("45", False)]
    assert len(report["problems"]) == 3


def test_a_quote_is_found_at_its_place_in_the_original_text() -> None:
    section = replace(SECTIONS[1], text="The bank’s  “client” shall\nanswer within thirty days.")
    answer = draft("Thirty days.", (section.id, 'the bank\'s "client" shall answer'))
    [cited] = examine(answer, {section.id: section})["citations"]
    assert section.text[slice(*cited["place"])] == "The bank’s  “client” shall\nanswer"
