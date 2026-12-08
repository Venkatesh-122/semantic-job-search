"""The interface every embedder implements: the real bge model and the test fake."""

from typing import Protocol

import numpy as np

from jobsearch.text.chunking import Tokenizer


class Embedder(Protocol):
    model_name: str  # part of embed_hash: a new model re-embeds everything
    dim: int
    tokenizer: Tokenizer  # chunking must count tokens the way this model does

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """(len(texts), dim) float32, each row unit length."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """(dim,) float32, unit length."""
        ...
