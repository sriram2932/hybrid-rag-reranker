"""BM25 keyword search, written from scratch with the standard library."""

import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Split text into lowercase word tokens."""
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Classic BM25 ranking over a fixed list of documents.

    k1 controls how fast term frequency saturates, b controls how much
    document length matters. The defaults (1.5 and 0.75) are the usual ones.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.docs = list(docs)
        self.doc_tokens = [tokenize(doc) for doc in self.docs]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.term_freqs = []
        self.doc_freq = {}
        for tokens in self.doc_tokens:
            counts = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self.term_freqs.append(counts)
            for token in counts:
                self.doc_freq[token] = self.doc_freq.get(token, 0) + 1
        self.num_docs = len(self.docs)

    def _idf(self, term):
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5))

    def score(self, query, doc_index):
        """BM25 score of one document for a query string."""
        score = 0.0
        length = self.doc_lengths[doc_index]
        for term in tokenize(query):
            tf = self.term_freqs[doc_index].get(term, 0)
            if tf == 0:
                continue
            idf = self._idf(term)
            denom = tf + self.k1 * (1 - self.b + self.b * length / self.avg_length)
            score += idf * (tf * (self.k1 + 1)) / denom
        return score

    def search(self, query, top_k=5):
        """Return a list of (doc_index, score), best first."""
        if not query or not query.strip():
            return []
        scored = [(i, self.score(query, i)) for i in range(self.num_docs)]
        scored = [(i, s) for i, s in scored if s > 0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
