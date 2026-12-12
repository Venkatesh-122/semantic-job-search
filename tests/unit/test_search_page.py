"""The search page is served by the API and stays in step with its parameters. No database."""

import re

import pytest
from fastapi.testclient import TestClient

from jobsearch.api.main import STATIC_DIR, create_app
from jobsearch.config import Settings
from jobsearch.db import make_engine
from jobsearch.embedding.fake import HashingEmbedder


@pytest.fixture(scope="module")
def client():
    engine = make_engine("postgresql+psycopg://nobody:nothing@127.0.0.1:1/none")  # never connected
    app = create_app(settings=Settings(_env_file=None), embedder=HashingEmbedder(), engine=engine)
    with TestClient(app) as test_client:
        yield test_client


def test_home_page_is_the_search_form(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<form id="search"' in response.text


def test_every_file_the_page_links_to_is_served(client):
    links = re.findall(r'(?:href|src)="(/static/[^"]+)"', client.get("/").text)
    assert len(links) == 3  # icon, stylesheet, script
    for link in links:
        assert client.get(link).status_code == 200, link


@pytest.mark.parametrize("path", ["/", "/static/app.js"])
def test_page_files_are_revalidated_and_limited_to_our_own_scripts(client, path):
    headers = client.get(path).headers
    assert headers["cache-control"] == "no-cache"
    assert headers["content-security-policy"] == "default-src 'self'"


def test_form_fields_are_real_search_parameters(client):
    html = client.get("/").text
    form = html[html.index("<form") : html.index("</form>")]
    fields = set(re.findall(r'<(?:input|select)[^>]*\bname="([^"]+)"', form))
    spec = client.get("/openapi.json").json()["paths"]["/search"]["get"]["parameters"]
    page_only = {"fit_only"}  # app.js turns it into experience_min and experience_max
    assert fields - page_only <= {parameter["name"] for parameter in spec}


def test_script_never_parses_feed_text_as_html():
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", script)
