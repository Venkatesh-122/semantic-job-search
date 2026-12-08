"""Token-aware sliding-window chunking.

Each chunk is `header + "\\n" + a window of the body`. Windows are measured in the embedding
model's own tokens, so the model never silently truncates a chunk, and every chunk repeats
the header ("title | company | location") so it still says which job it belongs to.
"""

import re
from dataclasses import dataclass
from typing import Protocol

from jobsearch.domain import CleanJob


class Tokenizer(Protocol):
    special_tokens: int  # tokens the model adds to every input, e.g. [CLS] and [SEP]

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character span of each token in `text`, special tokens excluded."""
        ...


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    text: str
    n_tokens: int  # what the model sees: special tokens + header + body window


class RegexTokenizer:
    """One token per word or punctuation mark. Fast and dependency-free, for tests.
    It undercounts real WordPiece tokens, so production chunking uses HFTokenizer."""

    special_tokens = 2
    _token = re.compile(r"\w+|[^\w\s]")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [m.span() for m in self._token.finditer(text)]


class HFTokenizer:
    """Adapter for a Hugging Face *fast* tokenizer, which can report character offsets."""

    def __init__(self, tokenizer) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("chunking needs a fast tokenizer (it reports character offsets)")
        self._tokenizer = tokenizer
        self.special_tokens = tokenizer.num_special_tokens_to_add(pair=False)

    @classmethod
    def from_pretrained(cls, name: str, **kwargs) -> "HFTokenizer":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(name, **kwargs))

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoding = self._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [(int(start), int(end)) for start, end in encoding["offset_mapping"]]


def embed_header(job: CleanJob) -> str:
    return f"{job.title} | {job.company} | {job.location}"


def embed_body(job: CleanJob) -> str:
    skills = f"Skills: {', '.join(job.skills)}.\n" if job.skills else ""
    return skills + job.description


def chunk_job(job: CleanJob, tokenizer: Tokenizer, *, chunk_tokens: int, overlap: int) -> list[Chunk]:
    return chunk_text(
        embed_header(job), embed_body(job), tokenizer, chunk_tokens=chunk_tokens, overlap=overlap
    )


def chunk_text(
    header: str, body: str, tokenizer: Tokenizer, *, chunk_tokens: int, overlap: int
) -> list[Chunk]:
    if not 0 <= overlap < chunk_tokens:
        raise ValueError("need 0 <= overlap < chunk_tokens")

    # A runaway title must not crowd out the body: the header gets at most a quarter.
    header_spans = tokenizer.offsets(header)
    max_header = chunk_tokens // 4
    if len(header_spans) > max_header:
        header = header[: header_spans[max_header - 1][1]]
        header_spans = header_spans[:max_header]

    fixed = tokenizer.special_tokens + len(header_spans)
    budget = chunk_tokens - fixed  # body tokens per chunk
    if budget <= overlap:
        raise ValueError(f"{chunk_tokens}-token chunks leave {budget} for text; overlap is {overlap}")

    spans = tokenizer.offsets(body)
    if not spans:
        return [Chunk(0, header, fixed)]
    return [
        Chunk(i, f"{header}\n{body[spans[start][0]:spans[end - 1][1]]}", fixed + end - start)
        for i, (start, end) in enumerate(_windows(spans, budget, overlap))
    ]


def _windows(spans: list[tuple[int, int]], budget: int, overlap: int) -> list[tuple[int, int]]:
    """Token windows [start, end) of at most `budget` tokens, overlapping by up to `overlap`.

    Cuts are moved to word starts, so a word's sub-word pieces ("embed", "##ding") stay
    together. Only when a single "word" is huge (a URL) does a cut land inside it.
    """
    n = len(spans)
    # Token i starts a word when whitespace separates it from token i - 1.
    word_start = [i == 0 or spans[i][0] > spans[i - 1][1] for i in range(n)]
    max_backoff = budget // 4

    windows: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + budget, n)
        if end < n:
            for candidate in range(end, max(start, end - max_backoff), -1):
                if word_start[candidate]:
                    end = candidate
                    break
        windows.append((start, end))
        if end == n:
            return windows
        # The next window starts `overlap` tokens back, at a word start. It always moves forward.
        start = next(
            (i for i in range(max(end - overlap, start + 1), end) if word_start[i]), end
        )
