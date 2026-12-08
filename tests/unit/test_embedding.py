import numpy as np
import pytest

from jobsearch.embedding.fake import HashingEmbedder


def test_fake_embedder_is_deterministic_unit_length_and_word_sensitive():
    embedder = HashingEmbedder()
    a, b, c = embedder.embed_passages(
        ["python data pipelines", "data pipelines in python", "react frontend screens"]
    )
    assert np.allclose(a, embedder.embed_passages(["python data pipelines"])[0])
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert float(a @ b) > float(a @ c)  # shared words -> closer


def test_fake_embedder_records_what_it_embedded():
    embedder = HashingEmbedder()
    embedder.embed_passages(["one", "two"])
    embedder.embed_query("queries are not passages")
    assert embedder.embedded_texts == ["one", "two"]


@pytest.fixture(scope="module")
def bge():
    hub = pytest.importorskip("huggingface_hub")
    if hub.try_to_load_from_cache("BAAI/bge-small-en-v1.5", "config.json") is None:
        pytest.skip("bge-small not downloaded yet")
    from jobsearch.embedding.bge import BgeEmbedder

    return BgeEmbedder()


def test_bge_vectors_match_the_schema_and_rank_sensibly(bge):
    query = bge.embed_query("kubernetes devops engineer")
    passages = bge.embed_passages(
        ["Run Kubernetes clusters and CI/CD pipelines.", "Design screens in Figma."]
    )
    assert query.shape == (384,) and query.dtype == np.float32
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-4)
    assert float(query @ passages[0]) > float(query @ passages[1])
    # The query instruction is applied to queries only, so the same text embeds differently.
    assert not np.allclose(bge.embed_query("python"), bge.embed_passages(["python"])[0])
