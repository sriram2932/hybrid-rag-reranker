"""TF-IDF vector search with cosine similarity, using scikit-learn."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorSearch:
    """Rank documents by cosine similarity to the query in TF-IDF space.

    No external service is involved. The vectors are built locally from the
    documents themselves, so the search works offline.
    """

    def __init__(self, docs):
        self.docs = list(docs)
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
        self.doc_vectors = self.vectorizer.fit_transform(self.docs)

    def search(self, query, top_k=5):
        """Return a list of (doc_index, score), best first."""
        if not query or not query.strip():
            return []
        query_vector = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vector, self.doc_vectors)[0]
        scored = [(i, float(sims[i])) for i in range(len(self.docs))]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
