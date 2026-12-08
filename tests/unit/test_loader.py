from datetime import datetime, timezone

import pytest

from jobsearch.ingest.loader import load_csv

HEADER = "job_id,title,company,location,work_mode,experience_min,experience_max,salary_min,salary_max,currency,posted_at,skills,description\n"
ROWS = [
    '1,Sr. Data Engineer,Acme Pvt. Ltd.,"Bengaluru, India",Hybrid,5,2,"12,00,000","20,00,000",inr,2026-11-20,K8s|Postgres,<p>Build <b>Airflow</b> pipelines</p>\n',
    "2,Senior Data Engineer,ACME,Bangalore,,,,,,,2026-11-25T10:00:00+05:30,,Same job reposted\n",
    "3,,Acme,Pune,,,,,,,2026-11-20,,no title\n",
    '4,QA Engineer,Bluefin,Remote,,,,,,,2026-11-20,,"Selenium suites"\n',
    "5,Analyst,Bluefin,Pune,sometimes,,,,,,2026-11-20,,x\n",
]


@pytest.fixture
def csv_path(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(HEADER + "".join(ROWS), encoding="utf-8")
    return path


def test_rejects_bad_rows_with_reasons_and_merges_duplicates(csv_path):
    result = load_csv(csv_path, "feed")
    assert result.rows_read == 5
    assert [r.reason for r in result.rejected] == [
        "missing title, company or location",
        "unknown work_mode: 'sometimes'",
    ]
    assert result.duplicates_merged == 1  # rows 1 and 2 are one job
    kept = {job.external_id for job in result.jobs}
    assert kept == {"2", "4"}  # the later posting of the duplicate wins


def test_parses_and_normalizes_fields(csv_path, tmp_path):
    only_first = tmp_path / "one.csv"
    only_first.write_text(HEADER + ROWS[0], encoding="utf-8")
    job = load_csv(only_first, "feed").jobs[0]
    assert (job.experience_min, job.experience_max) == (2, 5)  # swapped range repaired
    assert (job.salary_min, job.salary_max, job.currency) == (1_200_000, 2_000_000, "INR")
    assert job.description == "Build Airflow pipelines"
    assert job.work_mode == "hybrid" and job.source == "feed"
    assert {"kubernetes", "postgresql", "airflow"} <= set(job.skills)  # feed + extracted
    assert job.posted_at == datetime(2026, 11, 20, tzinfo=timezone.utc)


def test_infers_remote_work_mode_and_converts_offsets_to_utc(csv_path):
    jobs = {job.external_id: job for job in load_csv(csv_path).jobs}
    assert jobs["4"].work_mode == "remote"  # blank work_mode, remote location
    assert jobs["2"].posted_at == datetime(2026, 11, 25, 4, 30, tzinfo=timezone.utc)


def test_missing_required_columns_fail_fast(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("job_id,title\n1,Engineer\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_csv(path)
