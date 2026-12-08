"""A deterministic stand-in for the real model, for tests.

Feature hashing of words: texts that share words have higher cosine similarity, so tests
can assert real orderings without downloading a model. It also records every text it was
asked to embed, which is how the sync tests prove unchanged jobs are never re-embedded.
"""

import hashlib
import re

import numpy as np

from jobsearch.models import EMBEDDING_DIM
from jobsearch.text.chunking import RegexTokenizer

_WORD = re.compile(r"\w+")


class HashingEmbedder:
    model_name = "test/hashing-embedder"

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.tokenizer = RegexTokenizer()
        self.embedded_texts: list[str] = []  # every passage ever embedded, in order

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in _WORD.findall(text.lower()):
            digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self.dim] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:  # empty text: any fixed unit vector (cosine is undefined for zero)
            vector[0], norm = 1.0, 1.0
        return vector / norm

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.embedded_texts.extend(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)
