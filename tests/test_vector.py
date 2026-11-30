"""Tests for TF-IDF vector search."""

import pytest

from rag.vector import VectorSearch


def test_vector_search_ranks_matching_doc_first(docs):
    vector = VectorSearch([doc["text"] for doc in docs])
    ranked = vector.search("concrete curing hydration", top_k=3)
    assert ranked[0][0] == 1
    assert ranked[0][1] > 0


def test_scores_are_between_zero_and_one(docs):
    vector = VectorSearch([doc["text"] for doc in docs])
    for _index, score in vector.search("retention progress payment", top_k=3):
        assert 0.0 < score <= 1.0


def test_identical_text_scores_one():
    docs = ["retention money held back from payment", "concrete curing"]
    vector = VectorSearch(docs)
    ranked = vector.search("retention money held back from payment", top_k=2)
    assert ranked[0][0] == 0
    assert ranked[0][1] == pytest.approx(1.0, abs=1e-6)


def test_unknown_term_returns_no_results(docs):
    vector = VectorSearch([doc["text"] for doc in docs])
    assert vector.search("zyxwvu", top_k=3) == []


def test_empty_query_returns_no_results(docs):
    vector = VectorSearch([doc["text"] for doc in docs])
    assert vector.search("", top_k=3) == []
