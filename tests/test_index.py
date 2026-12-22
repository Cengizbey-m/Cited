from pathlib import Path

import numpy as np
import pytest

from cited.index import Index, VectorStore, fuse_hits, tokens
from conftest import SECTIONS, word_vectors


def ids(hits: list) -> list[str]:
    return [h.section.id for h in hits]


def test_tokens_drop_stop_words_and_word_endings() -> None:
    assert tokens("The reports were reporting on section 10.1") == ["report", "were", "report", "section", "10.1"]


def test_bm25_finds_the_exact_wording(index: Index) -> None:
    assert ids(index.search("breach of security safeguards", mode="bm25"))[0] == "PIPEDA s. 10.1(1)"


def test_bm25_returns_nothing_when_no_word_matches(index: Index) -> None:
    assert index.search("zebra", mode="bm25") == []


def test_vector_search_ranks_by_meaning(index: Index) -> None:
    assert ids(index.search("how many days", mode="vector"))[0] == "PIPEDA s. 8(3)"


def test_hybrid_search_uses_both_rankings(index: Index) -> None:
    assert ids(index.search("thirty days to respond", mode="hybrid"))[0] == "PIPEDA s. 8(3)"


def test_results_can_be_limited_to_one_act(index: Index) -> None:
    assert {h.section.act for h in index.search("report", act="PCMLTFA")} == {"PCMLTFA"}


def test_search_still_works_without_the_embedding_model() -> None:
    assert ids(Index(SECTIONS).search("suspect money laundering"))[0] == "PCMLTFA s. 7"


def test_an_empty_question_has_no_results(index: Index) -> None:
    assert index.search("   ") == []


def test_a_section_found_by_two_searches_moves_up(index: Index) -> None:
    first = index.search("breach", k=2, mode="bm25")
    second = index.search("suspect", k=1, mode="bm25") + first
    assert fuse_hits([first, second])[0].section.id == "PIPEDA s. 10.1(1)"


def test_vectors_have_to_match_the_sections() -> None:
    with pytest.raises(ValueError, match="one vector per section"):
        Index(SECTIONS, np.zeros((1, 4)), word_vectors)


def test_only_new_text_is_embedded(tmp_path: Path) -> None:
    embedded: list[str] = []

    def embed(texts: list[str]) -> np.ndarray:
        embedded.extend(texts)
        return word_vectors(texts)

    path = tmp_path / "vectors.npz"
    VectorStore(path).get(["breach", "days"], embed)
    vectors = VectorStore(path).get(["days", "suspect"], embed)
    assert embedded == ["breach", "days", "suspect"]
    assert vectors.shape == (2, 4)


def test_vectors_of_removed_sections_are_forgotten(tmp_path: Path) -> None:
    store = VectorStore(tmp_path / "vectors.npz")
    store.get(["breach", "days"], word_vectors)
    store.keep_only(["days"])
    with pytest.raises(KeyError, match="1 texts"):
        VectorStore(tmp_path / "vectors.npz").get(["breach", "days"])
