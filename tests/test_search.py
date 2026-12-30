import math

import pytest

from app.bm25 import BM25, tokenize
from app.chunking import chunk_document, load_chunks
from app.config import ROOT
from app.fusion import reciprocal_rank_fusion

HEADER = "---\ntitle: Test\ntype: policy\nupdated: 2026-01-01\nstatus: {}\n---\n\n"


def test_one_chunk_per_section():
    raw = HEADER.format("current") + "## First part\n\nHello.\n\n## Second part\n\nBye.\n"
    chunks = chunk_document("doc", raw)
    assert [c.id for c in chunks] == ["doc#first-part", "doc#second-part"]
    assert chunks[0].search_text == "Test: First part\nHello."


def test_long_sections_split_between_paragraphs():
    paragraphs = [f"p{i} " + "word " * 100 for i in range(5)]
    chunks = chunk_document(
        "doc", HEADER.format("current") + "## Long\n\n" + "\n\n".join(paragraphs)
    )
    assert [c.id for c in chunks] == ["doc#long~1", "doc#long~2", "doc#long~3"]
    assert {c.section_id for c in chunks} == {"doc#long"}
    assert sum(c.text.count("word") for c in chunks) == 500


def test_archived_documents_are_never_indexed():
    assert chunk_document("old", HEADER.format("archived") + "## A\n\nText") == []
    docs = {c.doc_id for c in load_chunks(ROOT / "data" / "docs")}
    assert "returns-and-refunds" in docs
    assert "returns-policy-2024-archived" not in docs


def test_missing_front_matter_is_an_error():
    with pytest.raises(ValueError, match="front matter"):
        chunk_document("doc", "## A\n\nText")


def test_tokenizer_keeps_codes_whole():
    assert tokenize("The KT-210 kettles") == ["kt-210", "kt", "210", "kettle"]


def test_bm25_matches_a_hand_calculation():
    index = BM25({"a": "red red fox", "b": "blue fox"}, k1=1.5, b=0.75)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2.5)
    [(doc, score)] = index.search("red", 5)
    assert doc == "a"
    assert score == pytest.approx(idf * 2 * 2.5 / norm)


def test_bm25_returns_nothing_without_shared_words():
    assert BM25({"a": "red fox"}).search("zebra", 5) == []


def test_rrf_rewards_items_found_by_both_methods():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)
    assert fused[0] == ("b", pytest.approx(1 / 62 + 1 / 61))
    assert [i for i, _ in fused] == ["b", "a", "d", "c"]
