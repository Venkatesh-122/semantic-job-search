"""Personalized re-ranking of the top retrieval candidates.

final = w_relevance * relevance + w_skills * skill_overlap + w_location * location_match
      + w_recency * recency + w_experience * experience_fit

Every signal is in [0, 1], so a weight reads as "how much this signal can move a job".
relevance is the retrieval score divided by the best candidate's, so the top hit is 1.0.
Signals the profile says nothing about (no skills given, say) are 0 for every candidate,
so they can't change the order.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from jobsearch.config import RerankWeights
from jobsearch.text.normalize import normalize_location
from jobsearch.text.skills import normalize_skill


@dataclass(frozen=True)
class UserProfile:
    skills: frozenset[str] = frozenset()
    locations: frozenset[str] = frozenset()
    experience_years: float | None = None

    @classmethod
    def build(
        cls,
        skills: Iterable[str] = (),
        locations: Iterable[str] = (),
        experience_years: float | None = None,
    ) -> "UserProfile":
        """Normalize what a user or agent typed: "K8s" -> kubernetes, "Bengaluru" -> bangalore."""
        return cls(
            skills=frozenset(s for s in (normalize_skill(x) for x in skills) if s),
            locations=frozenset(c for c in (normalize_location(x) for x in locations) if c),
            experience_years=experience_years,
        )


@dataclass(frozen=True)
class JobFacts:
    skills: tuple[str, ...]
    location: str
    location_norm: str
    work_mode: str
    posted_at: datetime
    experience_min: int | None
    experience_max: int | None


@dataclass(frozen=True)
class Signals:
    relevance: float
    skills: float
    location: float
    recency: float
    experience: float
    matched_skills: tuple[str, ...]
    age_days: float

    def score(self, w: RerankWeights) -> float:
        return (
            w.relevance * self.relevance
            + w.skills * self.skills
            + w.location * self.location
            + w.recency * self.recency
            + w.experience * self.experience
        )


def skill_overlap(profile: UserProfile, job: JobFacts) -> tuple[float, tuple[str, ...]]:
    """Share of the job's skills the user has: "you meet 3 of its 4 skills". Dividing by the
    job's skills (not the user's) doesn't punish people with broad skill sets."""
    if not profile.skills or not job.skills:
        return 0.0, ()
    matched = tuple(sorted(profile.skills.intersection(job.skills)))
    return len(matched) / len(job.skills), matched


def location_match(profile: UserProfile, job: JobFacts) -> float:
    if not profile.locations:
        return 0.0
    if job.location_norm in profile.locations:
        return 1.0
    if job.work_mode == "remote" or job.location_norm == "remote":
        return 1.0 if "remote" in profile.locations else 0.5  # workable from anywhere
    return 0.0


def recency(posted_at: datetime, now: datetime, half_life_days: float) -> tuple[float, float]:
    """Exponential decay: a posting half_life_days old scores 0.5, twice that 0.25."""
    age_days = max(0.0, (now - posted_at).total_seconds() / 86400)
    return 0.5 ** (age_days / half_life_days), age_days


def experience_fit(years: float | None, low: int | None, high: int | None) -> float:
    """1 inside the job's range; loses 0.25 per year outside it."""
    if years is None:
        return 0.0
    low_bound = low if low is not None else 0
    high_bound = high if high is not None else math.inf
    if low_bound <= years <= high_bound:
        return 1.0
    gap = low_bound - years if years < low_bound else years - high_bound
    return max(0.0, 1.0 - gap / 4)


def compute_signals(
    relevance: float, profile: UserProfile, job: JobFacts, now: datetime, half_life_days: float
) -> Signals:
    skills, matched = skill_overlap(profile, job)
    fresh, age_days = recency(job.posted_at, now, half_life_days)
    return Signals(
        relevance=relevance,
        skills=skills,
        location=location_match(profile, job),
        recency=fresh,
        experience=experience_fit(profile.experience_years, job.experience_min, job.experience_max),
        matched_skills=matched,
        age_days=age_days,
    )


def explain(signals: Signals, profile: UserProfile, job: JobFacts, retrieval: str, score: float) -> str:
    """One line a person (or the agent) can read back: why this job is here."""
    parts = [f"{retrieval} -> relevance {signals.relevance:.2f}"]
    if profile.skills:
        if signals.matched_skills:
            parts.append(
                f"skills {len(signals.matched_skills)}/{len(job.skills)} "
                f"({', '.join(signals.matched_skills)})"
            )
        else:
            parts.append("no profile skills matched")
    if profile.locations:
        if signals.location == 1.0:
            parts.append(f"location match ({job.location})")
        elif signals.location > 0:
            parts.append("remote, workable from your locations")
        else:
            parts.append(f"location {job.location} not preferred")
    days = int(signals.age_days)
    age = "today" if days == 0 else "yesterday" if days == 1 else f"{days} days ago"
    parts.append(f"posted {age} (recency {signals.recency:.2f})")
    if profile.experience_years is not None:
        span = f"{job.experience_min if job.experience_min is not None else '?'}-" \
               f"{job.experience_max if job.experience_max is not None else '?'}y"
        parts.append(f"experience fit {signals.experience:.2f} ({profile.experience_years:g}y vs {span})")
    return "; ".join(parts) + f" => score {score:.3f}"
