import itertools
import re

import pytest

from jobsearch.text.chunking import HFTokenizer, RegexTokenizer, chunk_job, chunk_text

WORDS = RegexTokenizer()
NUMBERED_TEXT = " ".join(f"w{i}" for i in range(1000))


class ThreeCharTokenizer:
    """Cuts every word into 3-character pieces, the way a sub-word tokenizer would."""

    special_tokens = 2

    def offsets(self, text):
        return [
            (i, min(i + 3, m.end()))
            for m in re.finditer(r"\S+", text)
            for i in range(m.start(), m.end(), 3)
        ]


def _body(chunk) -> str:
    return chunk.text.split("\n", 1)[1]


def test_short_job_is_one_chunk_with_header_and_skills(make_clean_job):
    chunks = chunk_job(make_clean_job(), WORDS, chunk_tokens=256, overlap=32)
    assert [c.text for c in chunks] == [
        "Data Engineer | Acme | Bangalore\nSkills: python, sql.\nBuild batch data pipelines."
    ]


def test_job_without_description_or_skills_is_still_searchable(make_clean_job):
    chunks = chunk_job(make_clean_job(description="", skills=()), WORDS, chunk_tokens=256, overlap=32)
    assert [c.text for c in chunks] == ["Data Engineer | Acme | Bangalore"]


def test_every_chunk_fits_the_model_and_repeats_the_header():
    chunks = chunk_text("T | C | L", NUMBERED_TEXT, WORDS, chunk_tokens=64, overlap=8)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("T | C | L\n")
        assert chunk.n_tokens == len(WORDS.offsets(chunk.text)) + WORDS.special_tokens
        assert chunk.n_tokens <= 64


def test_consecutive_chunks_overlap_and_together_cover_the_text():
    chunks = chunk_text("T | C | L", NUMBERED_TEXT, WORDS, chunk_tokens=64, overlap=8)
    for previous, following in itertools.pairwise(chunks):
        assert _body(following).split()[:8] == _body(previous).split()[-8:]
    covered = set().union(*(_body(c).split() for c in chunks))
    assert covered == set(NUMBERED_TEXT.split())


def test_cuts_fall_between_words_never_inside_them():
    pieces = ThreeCharTokenizer()
    text = " ".join(["internationalization", "observability", "kubernetes"] * 60)
    chunks = chunk_text("T", text, pieces, chunk_tokens=64, overlap=8)
    assert len(chunks) > 1
    for chunk in chunks:
        assert set(_body(chunk).split()) <= set(text.split())  # only whole words
        assert chunk.n_tokens <= 64


def test_rejects_settings_that_leave_no_room_for_text():
    with pytest.raises(ValueError):
        chunk_text("T", "a b c", WORDS, chunk_tokens=32, overlap=31)


# --- The real model tokenizer -------------------------------------------------------------

SAMPLE_DESCRIPTION = """About the role
We are looking for a Senior Data Engineer to design, build and operate the batch and
streaming pipelines that power our recommendation and analytics products.
What you'll do
Own ingestion from Kafka and third-party APIs into our lakehouse on AWS.
Model data with dbt and orchestrate workflows with Airflow; keep SLAs green.
Partner with ML engineers to productionize feature pipelines and embeddings.
What we're looking for
5+ years of experience with Python and SQL, including query optimization in PostgreSQL.
Hands-on experience with Spark, Kafka and containerized deployments on Kubernetes.
Comfort with observability tooling, data contracts and incident response.
Benefits
Hybrid work from our Bangalore office, learning budget, health insurance for family."""


@pytest.fixture(scope="module")
def bge_tokenizer():
    pytest.importorskip("transformers")
    try:
        return HFTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    except OSError:
        pytest.skip("bge tokenizer not downloaded yet (it is fetched in step 2's commands)")


def test_real_bge_tokenizer_counts_match_and_fit_the_limit(make_clean_job, bge_tokenizer):
    job = make_clean_job(description=" ".join([SAMPLE_DESCRIPTION] * 3))
    chunks = chunk_job(job, bge_tokenizer, chunk_tokens=256, overlap=32)
    assert len(chunks) >= 2
    for chunk in chunks:
        # Re-tokenizing the stored text gives exactly the count we budgeted for.
        assert len(bge_tokenizer.offsets(chunk.text)) + bge_tokenizer.special_tokens == chunk.n_tokens
        assert chunk.n_tokens <= 256
