"""Download the statutes as XML from Justice Canada's open-data repository and cut them into citable sections.

One record is one thing a lawyer would cite: a section, a subsection of a long section, or a single definition.
Keeping the citation as the record's id is what lets the rest of the system check an answer instead of trusting it.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

BASE_URL = "https://raw.githubusercontent.com/justicecanada/laws-lois-xml/main/eng"
OFFICIAL_URL = "https://laws-lois.justice.gc.ca/eng"
SPLIT_AT = 1400  # characters; longer sections are cut into their subsections


@dataclass(frozen=True)
class Source:
    key: str
    name: str
    path: str
    topic: str  # what people call it; goes into the embedded text


SOURCES = (
    Source("PIPEDA", "Personal Information Protection and Electronic Documents Act", "acts/P-8.6", "Privacy law"),
    Source(
        "PCMLTFA", "Proceeds of Crime (Money Laundering) and Terrorist Financing Act", "acts/P-24.501", "Money laundering law"
    ),
    Source(
        "PCMLTFR",
        "Proceeds of Crime (Money Laundering) and Terrorist Financing Regulations",
        "regulations/SOR-2002-184",
        "Money laundering regulations",
    ),
)
NAME = {source.key: source.name for source in SOURCES}
TOPIC = {source.key: source.topic for source in SOURCES}
PATH = {source.key: source.path for source in SOURCES}


@dataclass(frozen=True)
class Section:
    id: str  # "PIPEDA s. 10.1(1)"
    act: str  # "PIPEDA"
    section: str  # "10.1", the number without subsections; evaluation labels use this
    title: str  # marginal note, or the heading above it
    part: str  # "Breaches of Security Safeguards"
    text: str

    @property
    def group(self) -> str:
        """The section without its subsection, the level the evaluation set is labelled at: "PIPEDA s. 10.1"."""
        return f"{self.act} {self.section}" if self.section.startswith("Sch.") else f"{self.act} s. {self.section}"

    @property
    def searchable(self) -> str:
        return f"{self.title}. {self.part}. {self.text}"

    @property
    def embeddable(self) -> str:
        """Topic and title first, then the start of the text: long sections dilute a small embedding model."""
        return f"{TOPIC.get(self.act, self.act)}. {self.title}. {self.text[:700]}"

    @property
    def url(self) -> str:
        """Where Justice Canada publishes this section. The schedules have no page of their own."""
        page = "FullText" if self.section.startswith("Sch.") else f"section-{self.section}"
        return f"{OFFICIAL_URL}/{PATH[self.act]}/{page}.html"


SKIP = {"HistoricalNote", "Footnote", "FootnoteRef", "MarginalNote", "DefinedTermFr"}


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.;:)])", r"\1", text)


def _flat(node: ET.Element, skip_first_label: bool = False) -> str:
    """Text of a node in reading order, without history notes and marginal notes."""
    parts: list[str] = []

    def walk(element: ET.Element) -> None:
        nonlocal skip_first_label
        if element.tag in SKIP:
            return
        if element.tag == "Label" and skip_first_label:
            skip_first_label = False
        elif element.text:
            parts.append(element.text)
        for child in element:
            walk(child)
            parts.append(child.tail or " ")

    walk(node)
    return _clean(" ".join(parts))


def _note(node: ET.Element) -> str:
    found = node.find("MarginalNote")
    return _clean("".join(found.itertext())) if found is not None else ""


def _label(node: ET.Element) -> str:
    found = node.find("Label")
    return _clean("".join(found.itertext())) if found is not None else ""


def _term(definition: ET.Element) -> str:
    found = definition.find(".//DefinedTermEn")
    return _clean("".join(found.itertext())) if found is not None else ""


def _section_records(node: ET.Element, act: str, part: str) -> Iterator[Section]:
    number = _label(node)
    title = _note(node) or part
    whole = _flat(node, skip_first_label=True)
    if not number or not whole or (whole.startswith("[Repealed") and len(whole) < 80):
        return
    cite = f"{act} s. {number}"

    definitions = [d for d in node.iter("Definition") if _term(d)]
    for d in definitions:
        text = _flat(d)
        if "[Repealed" not in text:
            yield Section(f"{cite} “{_term(d)}”", act, number, f"Definition of {_term(d)}", part, text)

    subsections = [s for s in node.findall("Subsection") if s.find(".//Definition") is None]
    if not definitions and (len(whole) <= SPLIT_AT or len(subsections) < 2):
        yield Section(cite, act, number, title, part, whole)
        return
    for sub in subsections:
        text = _flat(sub, skip_first_label=True)
        if text and not text.startswith("[Repealed"):
            yield Section(f"{cite}{_label(sub)}", act, number, _note(sub) or title, part, text)


def _principles(root: ET.Element, act: str) -> Iterator[Section]:
    """PIPEDA keeps its ten fair information principles in Schedule 1: headings like "4.3 Principle 3" and bold numbers."""
    for schedule in root.iterfind(".//Schedule/DocumentInternal"):
        number, title = "", ""
        for element in schedule:
            if element.tag == "GroupHeading":
                heading = re.match(r"(4\.\d+)\s+(.+)", _flat(element))
                number, title = heading.groups() if heading else ("", "")
                continue
            if element.tag != "Provision" or not number:
                continue
            text = _flat(element)
            clause = re.match(r"(4\.\d+\.\d+)\s+(.+)", text)
            if clause:
                number, text = clause.groups()
            if len(text) > 30:
                principle = ".".join(number.split(".")[:2])
                yield Section(f"{act} Sch. 1, {number}", act, f"Sch. 1, {principle}", title, "Schedule 1", text)


def parse(xml: bytes, act: str) -> list[Section]:
    root = ET.fromstring(xml)
    body = root.find("Body")
    if body is None:
        raise ValueError(f"{act}: no <Body> in the XML")
    records: list[Section] = []
    part = ""
    for node in body:
        if node.tag == "Heading":
            titles = [_clean("".join(t.itertext())) for t in node.iter("TitleText")]
            part = titles[-1] if titles else part
        elif node.tag == "Section":
            records.extend(_section_records(node, act, part))
    if act == "PIPEDA":
        records.extend(_principles(root, act))
    seen: dict[str, Section] = {}
    for record in records:
        seen.setdefault(record.id, record)
    return list(seen.values())


def download(source: Source, client: httpx.Client) -> bytes:
    response = client.get(f"{BASE_URL}/{source.path}.xml")
    response.raise_for_status()
    return response.content


def ingest(out: Path) -> list[Section]:
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        sections = [s for source in SOURCES for s in parse(download(source, client), source.key)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in sections), encoding="utf-8")
    return sections


def load(path: Path) -> list[Section]:
    with path.open(encoding="utf-8") as lines:
        return [Section(**json.loads(line)) for line in lines if line.strip()]
