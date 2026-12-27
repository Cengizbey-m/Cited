from __future__ import annotations

import json
from pathlib import Path

import pytest

from cited.laws import Section, load, parse

DATA = Path(__file__).parent.parent / "data"

STATUTE = """<Statute><Body>
<Heading level="1"><TitleText>Breaches of Security Safeguards</TitleText></Heading>
<Section><MarginalNote>Report to Commissioner</MarginalNote><Label>10.1</Label>
  <Subsection><Label>(1)</Label><Text>An organization shall report {long}</Text>
    <Paragraph><Label>(a)</Label><Text>the breach ; and</Text></Paragraph></Subsection>
  <Subsection><MarginalNote>Form</MarginalNote><Label>(2)</Label><Text>The report shall contain the prescribed information.</Text></Subsection>
  <HistoricalNote>2015, c. 32, s. 10</HistoricalNote></Section>
<Section><Label>2</Label><Subsection><Label>(1)</Label>
  <Definition><Text><DefinedTermEn>record</DefinedTermEn> includes any correspondence.</Text></Definition></Subsection></Section>
<Section><Label>3</Label><Text>[Repealed, 2015, c. 32, s. 3]</Text></Section>
</Body>
<Schedule><DocumentInternal>
  <GroupHeading><TitleText>4.3 Principle 3 Consent</TitleText></GroupHeading>
  <Provision><Text><Emphasis>4.3.8</Emphasis></Text><Provision><Text>An individual may withdraw consent at any time.</Text></Provision></Provision>
</DocumentInternal></Schedule></Statute>""".replace("{long}", "x" * 1500)


def test_a_long_section_is_cut_into_citable_subsections() -> None:
    found = {s.id: s for s in parse(STATUTE.encode(), "PIPEDA")}
    assert list(found) == ["PIPEDA s. 10.1(1)", "PIPEDA s. 10.1(2)", "PIPEDA s. 2 “record”", "PIPEDA Sch. 1, 4.3.8"]
    assert found["PIPEDA s. 10.1(1)"].text.endswith("(a) the breach; and")
    assert found["PIPEDA s. 10.1(2)"].title == "Form"
    assert found["PIPEDA s. 10.1(1)"].part == "Breaches of Security Safeguards"
    assert "c. 32" not in found["PIPEDA s. 10.1(2)"].text


def test_sections_are_grouped_at_the_level_people_cite() -> None:
    groups = [s.group for s in parse(STATUTE.encode(), "PIPEDA")]
    assert groups == ["PIPEDA s. 10.1", "PIPEDA s. 10.1", "PIPEDA s. 2", "PIPEDA Sch. 1, 4.3"]


def test_a_file_that_is_not_a_statute_is_refused() -> None:
    with pytest.raises(ValueError, match="no <Body>"):
        parse(b"<html/>", "PIPEDA")


@pytest.mark.parametrize(
    ("section", "wording"),
    [
        ("PIPEDA s. 8", "thirty days after receipt"),
        ("PIPEDA s. 10.1", "real risk of significant harm"),
        ("PIPEDA Sch. 1, 4.3", "withdraw consent"),
        ("PCMLTFA s. 8", "disclose"),
        ("PCMLTFR s. 126", "24 consecutive hours"),
        ("PCMLTFR s. 148", "at least five years"),
    ],
)
def test_the_shipped_sections_say_what_the_law_says(section: str, wording: str) -> None:
    text = " ".join(s.text for s in load(DATA / "sections.jsonl") if s.group == section)
    assert wording in text


def test_every_label_in_the_question_set_points_at_a_real_section() -> None:
    sections = load(DATA / "sections.jsonl")
    assert len({s.id for s in sections}) == len(sections)
    groups = {s.group for s in sections}
    cases = [json.loads(line) for line in (DATA / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {g for c in cases for g in c["sections"]} <= groups
    assert all(bool(c["sections"]) == (c["kind"] == "answerable") for c in cases)


@pytest.mark.parametrize(
    ("section", "url"),
    [
        (("PIPEDA s. 10.1(1)", "PIPEDA", "10.1"), "acts/P-8.6/section-10.1.html"),
        (("PCMLTFR s. 7(1)", "PCMLTFR", "7"), "regulations/SOR-2002-184/section-7.html"),
        (("PIPEDA Sch. 1, 4.1.3", "PIPEDA", "Sch. 1, 4.1"), "acts/P-8.6/FullText.html"),
    ],
)
def test_every_section_links_to_the_official_text(section: tuple[str, str, str], url: str) -> None:
    assert Section(*section, "title", "part", "text").url == f"https://laws-lois.justice.gc.ca/eng/{url}"
