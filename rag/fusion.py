"""Reciprocal rank fusion and the deterministic reranker."""

from .bm25 import tokenize


def reciprocal_rank_fusion(rankings, k=60):
    """Combine ranked lists into one fused ranking.

    Each ranking is a list of (doc_index, score), best first. A document
    earns 1 / (k + rank) from each list it appears in, where rank starts
    at 1. Documents that rank well in both lists beat documents that rank
    well in only one. The constant k=60 is the usual value.
    """
    fused = {}
    for ranking in rankings:
        for rank, (doc_index, _score) in enumerate(ranking, start=1):
            fused[doc_index] = fused.get(doc_index, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return ordered


def term_overlap(query, doc_text):
    """Fraction of distinct query terms that appear in the document."""
    query_terms = set(tokenize(query))
    if not query_terms:
        return 0.0
    doc_terms = set(tokenize(doc_text))
    return len(query_terms & doc_terms) / len(query_terms)


def rerank(query, candidates, docs, weights=(0.4, 0.4, 0.2)):
    """Rerank fused candidates with a deterministic weighted blend.

    candidates: list of dicts with keys "doc_index", "bm25", "vector",
    "fusion". Each signal is normalised to 0-1 across the candidate set
    before blending, so no single signal can swamp the others just by
    being on a bigger scale. weights are (bm25, vector, overlap).
    Returns the candidates sorted best first, each with a "rerank" score.
    """
    if not candidates:
        return []
    max_bm25 = max(c["bm25"] for c in candidates) or 1.0
    max_vector = max(c["vector"] for c in candidates) or 1.0
    w_bm25, w_vector, w_overlap = weights
    reranked = []
    for candidate in candidates:
        overlap = term_overlap(query, docs[candidate["doc_index"]])
        score = (
            w_bm25 * (candidate["bm25"] / max_bm25)
            + w_vector * (candidate["vector"] / max_vector)
            + w_overlap * overlap
        )
        reranked.append({**candidate, "overlap": overlap, "rerank": score})
    reranked.sort(key=lambda item: (-item["rerank"], item["doc_index"]))
    return reranked
