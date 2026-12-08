import pytest

from jobsearch.text.normalize import dedup_key, expand_location_aliases, normalize_location


@pytest.mark.parametrize(
    "query, expected",
    [
        ("ETL jobs in Bengaluru", "ETL jobs in Bengaluru bangalore"),
        ("python gurugram or NYC", "python gurugram or NYC gurgaon new york"),
        ("python developer pune", "python developer pune"),  # already canonical: unchanged
        ("sfdc admin", "sfdc admin"),  # whole words only: "sf" inside "sfdc" is not an alias
    ],
)
def test_query_city_aliases_gain_their_canonical_name(query, expected):
    assert expand_location_aliases(query) == expected


def test_dedup_key_merges_formatting_variants_of_one_job():
    a = dedup_key("Sr. Data Engineer", "Acme Pvt. Ltd.", "Bengaluru, Karnataka, India")
    b = dedup_key("senior  data engineer", "ACME", "Bangalore")
    assert a == b == "senior data engineer|acme|bangalore"


def test_dedup_key_keeps_different_jobs_apart():
    keys = {dedup_key(title, "Acme", "Pune") for title in ("C++ Developer", "C# Developer", "C Developer")}
    keys.add(dedup_key("C Developer", "Acme Labs", "Pune"))  # different company
    keys.add(dedup_key("C Developer", "Acme", "Mumbai"))  # different city
    assert len(keys) == 5


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Bengaluru, Karnataka, India", "bangalore"),
        ("New York City, NY", "new york"),
        ("Gurugram (Hybrid)", "gurgaon"),
        ("Zürich", "zurich"),
        ("Remote - India", "remote"),
        ("Anywhere", "remote"),
        ("WFH", "remote"),
        ("", ""),
    ],
)
def test_normalize_location(raw, expected):
    assert normalize_location(raw) == expected
