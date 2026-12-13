from datetime import UTC, datetime, timedelta

import pytest

from jobsearch.config import RerankWeights
from jobsearch.search.rerank import (
    JobFacts,
    UserProfile,
    compute_signals,
    experience_fit,
    explain,
    location_match,
    recency,
    skill_overlap,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def facts(**overrides) -> JobFacts:
    fields = {"skills": ("airflow", "python", "spark", "sql"), "location": "Pune", "location_norm": "pune",
                  "work_mode": "hybrid", "posted_at": NOW - timedelta(days=14),
                  "experience_min": 3, "experience_max": 6}
    fields.update(overrides)
    return JobFacts(**fields)


def test_profile_input_is_normalized():
    profile = UserProfile.build(["K8s", "Postgres", " "], ["Bengaluru, India"], 4)
    assert profile.skills == {"kubernetes", "postgresql"}
    assert profile.locations == {"bangalore"}


def test_skill_overlap_is_the_share_of_the_jobs_skills_the_user_has():
    profile = UserProfile.build(["python", "sql", "kafka"])
    assert skill_overlap(profile, facts()) == (0.5, ("python", "sql"))
    assert skill_overlap(UserProfile(), facts()) == (0.0, ())


@pytest.mark.parametrize(
    "preferred, job, expected",
    [
        (["Pune"], facts(), 1.0),
        (["Pune"], facts(location_norm="remote", work_mode="remote"), 0.5),
        (["Remote"], facts(location_norm="remote", work_mode="remote"), 1.0),
        (["Mumbai"], facts(), 0.0),
        ([], facts(), 0.0),
    ],
)
def test_location_match(preferred, job, expected):
    assert location_match(UserProfile.build(locations=preferred), job) == expected


def test_recency_halves_every_half_life_and_ignores_future_dates():
    assert recency(NOW, NOW, 14)[0] == pytest.approx(1.0)
    assert recency(NOW - timedelta(days=14), NOW, 14)[0] == pytest.approx(0.5)
    assert recency(NOW - timedelta(days=28), NOW, 14)[0] == pytest.approx(0.25)
    assert recency(NOW + timedelta(days=3), NOW, 14)[0] == pytest.approx(1.0)


def test_experience_fit_inside_and_outside_the_range():
    assert experience_fit(4, 3, 6) == 1.0
    assert experience_fit(2, 3, 6) == pytest.approx(0.75)
    assert experience_fit(11, 3, 6) == 0.0
    assert experience_fit(20, 3, None) == 1.0  # open-ended range
    assert experience_fit(None, 3, 6) == 0.0  # no profile experience: neutral for everyone


def test_weights_decide_whether_profile_fit_can_beat_retrieval_relevance():
    profile = UserProfile.build(["kafka", "python"], ["Bangalore"], 6)
    strong_match = compute_signals(0.95, UserProfile(), facts(), NOW, 14)  # best retrieval, poor fit
    good_fit = compute_signals(
        0.70, profile, facts(skills=("kafka", "python"), location_norm="bangalore"), NOW, 14
    )
    relevance_only = RerankWeights(relevance=1, skills=0, location=0, recency=0, experience=0)
    assert strong_match.score(relevance_only) > good_fit.score(relevance_only)
    assert good_fit.score(RerankWeights()) > strong_match.score(RerankWeights())


def test_explanation_names_every_signal_that_applied():
    profile = UserProfile.build(["python", "sql"], ["Pune"], 4)
    job = facts()
    signals = compute_signals(0.8, profile, job, NOW, 14)
    text = explain(signals, profile, job, "keyword #2 + vector #1 (similarity 0.81)", 0.7)
    for fragment in ["keyword #2", "relevance 0.80", "skills 2/4 (python, sql)",
                     "location match (Pune)", "posted 14 days ago (recency 0.50)",
                     "experience fit 1.00 (4y vs 3-6y)", "score 0.700"]:
        assert fragment in text


@pytest.mark.parametrize("days, words", [(0, "posted today"), (1, "posted yesterday"), (2, "posted 2 days ago")])
def test_explanation_words_the_age_naturally(days, words):
    job = facts(posted_at=NOW - timedelta(days=days))
    signals = compute_signals(0.8, UserProfile(), job, NOW, 14)
    assert words in explain(signals, UserProfile(), job, "keyword #1", 0.7)
