"""The retrieval pipeline: BM25 plus vector search, fused, then reranked."""

from .bm25 import BM25
from .docs import body_text, load_docs
from .fusion import reciprocal_rank_fusion, rerank
from .llm_client import get_client
from .vector import VectorSearch

CANDIDATE_POOL = 5


class RagPipeline:
    """Build the indexes once, then answer questions against them."""

    def __init__(self, docs=None, docs_dir=None, client=None):
        self.docs = docs if docs is not None else load_docs(docs_dir)
        self.texts = [doc["text"] for doc in self.docs]
        self.bm25 = BM25(self.texts)
        self.vector = VectorSearch(self.texts)
        self.client = client if client is not None else get_client()

    def search(self, query, top_k=3):
        """Return the top_k reranked results for a query.

        Each result is a dict with the doc id, title, a snippet, and the
        bm25, vector, fusion, overlap, and rerank scores.
        """
        if not query or not query.strip():
            return []
        bm25_ranking = self.bm25.search(query, top_k=CANDIDATE_POOL)
        vector_ranking = self.vector.search(query, top_k=CANDIDATE_POOL)
        bm25_scores = dict(bm25_ranking)
        vector_scores = dict(vector_ranking)
        fused = reciprocal_rank_fusion([bm25_ranking, vector_ranking])
        candidates = [
            {
                "doc_index": doc_index,
                "bm25": bm25_scores.get(doc_index, 0.0),
                "vector": vector_scores.get(doc_index, 0.0),
                "fusion": fusion_score,
            }
            for doc_index, fusion_score in fused
        ]
        reranked = rerank(query, candidates, self.texts)
        results = []
        for rank, item in enumerate(reranked[:top_k], start=1):
            doc = self.docs[item["doc_index"]]
            snippet = body_text(doc["text"])[:240]
            results.append(
                {
                    "rank": rank,
                    "id": doc["id"],
                    "title": doc["title"],
                    "snippet": snippet,
                    "bm25": round(item["bm25"], 4),
                    "vector": round(item["vector"], 4),
                    "fusion": round(item["fusion"], 4),
                    "overlap": round(item["overlap"], 4),
                    "score": round(item["rerank"], 4),
                }
            )
        return results

    def ask(self, query, top_k=3):
        """Answer a question from the retrieved docs, with citations.

        Returns a dict with "answer", "sources" (the ranked results), and
        "client" (which LLM client produced the answer).
        """
        results = self.search(query, top_k=top_k)
        chunks = [
            {"text": self.docs[self._index_of(result)]["text"]}
            for result in results
        ]
        answer = self.client.complete(query, chunks)
        return {"answer": answer, "sources": results, "client": self.client.name}

    def _index_of(self, result):
        for i, doc in enumerate(self.docs):
            if doc["id"] == result["id"]:
                return i
        raise KeyError(result["id"])
