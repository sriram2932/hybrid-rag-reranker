"""Tests for reciprocal rank fusion and the reranker."""

from rag.fusion import reciprocal_rank_fusion, rerank, term_overlap


def test_fusion_rewards_docs_ranked_well_in_both_lists():
    both = [(0, 1.0), (1, 0.5)]
    one = [(1, 1.0), (2, 0.5)]
    fused = reciprocal_rank_fusion([both, one])
    assert fused[0][0] == 1


def test_fusion_score_falls_with_rank():
    ranking = [(0, 1.0), (1, 0.5), (2, 0.2)]
    fused = dict(reciprocal_rank_fusion([ranking]))
    assert fused[0] > fused[1] > fused[2]


def test_term_overlap_is_a_fraction():
    assert term_overlap("retention payment", "retention is money") == 0.5
    assert term_overlap("retention payment", "retention payment here") == 1.0
    assert term_overlap("retention payment", "nothing relevant") == 0.0


def test_rerank_scores_are_sorted_descending(docs):
    texts = [doc["text"] for doc in docs]
    candidates = [
        {"doc_index": 0, "bm25": 2.0, "vector": 0.3, "fusion": 0.03},
        {"doc_index": 1, "bm25": 0.5, "vector": 0.9, "fusion": 0.02},
        {"doc_index": 2, "bm25": 1.0, "vector": 0.5, "fusion": 0.02},
    ]
    reranked = rerank("retention payment", candidates, texts)
    scores = [item["rerank"] for item in reranked]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_rerank_overlap_breaks_a_tie():
    texts = [
        "retention payment money",
        "retention only here",
    ]
    candidates = [
        {"doc_index": 0, "bm25": 1.0, "vector": 0.5, "fusion": 0.02},
        {"doc_index": 1, "bm25": 1.0, "vector": 0.5, "fusion": 0.02},
    ]
    reranked = rerank("retention payment", candidates, texts)
    assert reranked[0]["doc_index"] == 0
    assert reranked[0]["overlap"] > reranked[1]["overlap"]


def test_rerank_empty_candidates_returns_empty(docs):
    assert rerank("retention", [], [doc["text"] for doc in docs]) == []
