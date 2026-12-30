"""Small stand-ins for the models, so tests run in a second without downloads."""

import hashlib

import numpy as np

from app.bm25 import tokenize


class FakeEmbedder:
    """Hashes words into 384 buckets: texts that share words get similar vectors."""

    name = "fake"
    dimensions = 384

    def __init__(self):
        self.embedded = 0

    def _vector(self, text):
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimensions] += 1
        return vector / max(float(np.linalg.norm(vector)), 1.0)

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text):
        return self._vector(text)


class FakeReranker:
    """Scores by shared words. No shared words gives a score far below the limit."""

    def score(self, query, texts):
        words = set(tokenize(query))
        return [len(words & set(tokenize(t))) * 3.0 - 10.0 for t in texts]


class FakeClient:
    def __init__(self, reply="Yes [1].", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def complete(self, system, user):
        self.calls.append((system, user))
        if self.error:
            raise self.error
        return self.reply
