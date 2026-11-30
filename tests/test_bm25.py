"""Tests for the from-scratch BM25 ranker."""

from rag.bm25 import BM25, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Retention, 5 Percent!") == ["retention", "5", "percent"]


def test_exact_term_match_ranks_matching_doc_first(docs):
    bm25 = BM25([doc["text"] for doc in docs])
    ranked = bm25.search("curing concrete", top_k=3)
    assert ranked[0][0] == 1
    assert ranked[0][1] > 0


def test_repeated_term_scores_higher():
    docs = ["retention retention retention", "retention once", "nothing here"]
    bm25 = BM25(docs)
    ranked = bm25.search("retention", top_k=3)
    assert ranked[0][0] == 0
    assert ranked[0][1] > ranked[1][1]


def test_unknown_term_returns_no_results(docs):
    bm25 = BM25([doc["text"] for doc in docs])
    assert bm25.search("zyxwvu", top_k=3) == []


def test_empty_query_returns_no_results(docs):
    bm25 = BM25([doc["text"] for doc in docs])
    assert bm25.search("", top_k=3) == []
    assert bm25.search("   ", top_k=3) == []


def test_scores_are_deterministic(docs):
    bm25 = BM25([doc["text"] for doc in docs])
    first = bm25.search("retention payment", top_k=3)
    second = bm25.search("retention payment", top_k=3)
    assert first == second
