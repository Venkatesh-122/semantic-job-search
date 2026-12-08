"""BAAI/bge-small-en-v1.5 through sentence-transformers."""

import os
import threading

import numpy as np

from jobsearch.config import Settings
from jobsearch.models import EMBEDDING_DIM
from jobsearch.text.chunking import HFTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # no fork warnings under uvicorn


def _dimension(model) -> int:
    for name in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
        method = getattr(model, name, None)
        if method is not None:
            return int(method())
    return int(model.encode(["probe"]).shape[1])


class BgeEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 64,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        device: str = "cpu",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = _dimension(self._model)
        if self.dim != EMBEDDING_DIM:
            raise ValueError(
                f"{model_name} produces {self.dim}-dim vectors but the schema stores "
                f"vector({EMBEDDING_DIM}); changing models needs a migration first"
            )
        self.max_seq_length = int(self._model.max_seq_length)
        self.tokenizer = HFTokenizer(self._model.tokenizer)
        # FastAPI runs sync endpoints in a thread pool, and a Hugging Face fast tokenizer
        # shared across threads can fail with "Already borrowed". Inference is CPU-bound
        # and torch already uses every core, so serializing calls costs no throughput.
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> "BgeEmbedder":
        embedder = cls(
            settings.embedding_model,
            batch_size=settings.embedding_batch_size,
            query_instruction=settings.query_instruction,
        )
        if settings.chunk_tokens > embedder.max_seq_length:
            raise ValueError(
                f"chunk_tokens={settings.chunk_tokens} exceeds the model's "
                f"{embedder.max_seq_length}-token limit; chunks would be truncated"
            )
        return embedder

    def _encode(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return self._encode_unlocked(texts)

    def _encode_unlocked(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,  # unit length: cosine similarity == dot product
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode(list(texts))

    def embed_query(self, text: str) -> np.ndarray:
        # bge v1.5 was trained with this instruction on short queries (not on passages).
        return self._encode([self.query_instruction + text])[0]
