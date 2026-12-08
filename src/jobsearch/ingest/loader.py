"""Read a jobs CSV into CleanJob records, reject bad rows with a reason, merge duplicates.

CSV contract (header names; extra columns are ignored):
  required: job_id, title, company, location, posted_at
  optional: source, description (HTML allowed), work_mode, experience_min, experience_max,
            salary_min, salary_max, currency, skills ("|", "," or ";" separated)
"""

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from jobsearch.domain import CleanJob
from jobsearch.text.cleaning import clean_description, clean_field
from jobsearch.text.normalize import normalize_location
from jobsearch.text.skills import extract_skills, normalize_skill

REQUIRED_COLUMNS = ("job_id", "title", "company", "location", "posted_at")

_WORK_MODES = {
    "remote": "remote", "fully remote": "remote", "wfh": "remote", "work from home": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite", "on-site": "onsite", "on site": "onsite", "office": "onsite",
    "in office": "onsite", "in-office": "onsite",
}
_SKILL_SEPARATORS = re.compile(r"[|,;]")

csv.field_size_limit(10_000_000)  # HTML descriptions can exceed the 128 KB default


class RowError(ValueError):
    """A row that can't become a valid job. The loader records it and moves on."""


@dataclass(frozen=True)
class RejectedRow:
    line: int
    reason: str


@dataclass
class LoadResult:
    jobs: list[CleanJob]
    rows_read: int
    duplicates_merged: int
    rejected: list[RejectedRow] = field(default_factory=list)


def parse_int(raw: str | None, name: str) -> int | None:
    text = (raw or "").strip().replace(",", "").replace("_", "")
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        raise RowError(f"{name} is not a number: {raw!r}") from None


def parse_datetime(raw: str | None) -> datetime:
    text = (raw or "").strip()
    try:
        value = datetime.fromisoformat(text)  # dates and datetimes, with or without offset
    except ValueError:
        raise RowError(f"posted_at is not an ISO date: {raw!r}") from None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def parse_work_mode(raw: str | None, location_norm: str) -> str:
    key = " ".join((raw or "").lower().split())
    if not key:
        return "remote" if location_norm == "remote" else "onsite"
    if key not in _WORK_MODES:
        raise RowError(f"unknown work_mode: {raw!r}")
    return _WORK_MODES[key]


def _ordered_range(low: int | None, high: int | None, name: str) -> tuple[int | None, int | None]:
    if (low is not None and low < 0) or (high is not None and high < 0):
        raise RowError(f"{name} range is negative")
    if low is not None and high is not None and low > high:
        return high, low  # a swapped range is a common feed error, not a reason to drop the job
    return low, high


def clean_row(row: dict[str, str], default_source: str) -> CleanJob:
    title, company = clean_field(row.get("title")), clean_field(row.get("company"))
    location = clean_field(row.get("location"))
    if not title or not company or not location:
        raise RowError("missing title, company or location")
    external_id = (row.get("job_id") or "").strip()
    if not external_id:
        raise RowError("missing job_id")

    description = clean_description(row.get("description"))
    experience = _ordered_range(
        parse_int(row.get("experience_min"), "experience_min"),
        parse_int(row.get("experience_max"), "experience_max"),
        "experience",
    )
    salary = _ordered_range(
        parse_int(row.get("salary_min"), "salary_min"),
        parse_int(row.get("salary_max"), "salary_max"),
        "salary",
    )
    # Skills given by the feed, plus skills found in the text, under canonical names.
    given = {normalize_skill(s) for s in _SKILL_SEPARATORS.split(row.get("skills") or "")}
    skills = (given - {""}) | set(extract_skills(f"{title}\n{description}"))

    return CleanJob(
        source=(row.get("source") or "").strip() or default_source,
        external_id=external_id,
        title=title,
        company=company,
        location=location,
        work_mode=parse_work_mode(row.get("work_mode"), normalize_location(location)),
        description=description,
        posted_at=parse_datetime(row.get("posted_at")),
        skills=tuple(skills),
        experience_min=experience[0],
        experience_max=experience[1],
        salary_min=salary[0],
        salary_max=salary[1],
        currency=(row.get("currency") or "").strip().upper() or None,
    )


def dedup_jobs(jobs: list[CleanJob]) -> tuple[list[CleanJob], int]:
    """One job per dedup key; the most recently posted copy wins."""
    best: dict[str, CleanJob] = {}
    for job in jobs:
        current = best.get(job.dedup_key)
        if current is None or job.posted_at >= current.posted_at:
            best[job.dedup_key] = job
    return list(best.values()), len(jobs) - len(best)


def load_csv(path: str | Path, default_source: str = "default") -> LoadResult:
    jobs: list[CleanJob] = []
    rejected: list[RejectedRow] = []
    rows_read = 0
    with open(path, newline="", encoding="utf-8-sig") as handle:  # -sig: tolerate Excel's BOM
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        for row in reader:
            rows_read += 1
            try:
                jobs.append(clean_row(row, default_source))
            except RowError as exc:
                rejected.append(RejectedRow(reader.line_num, str(exc)))
    unique, merged = dedup_jobs(jobs)
    return LoadResult(jobs=unique, rows_read=rows_read, duplicates_merged=merged, rejected=rejected)
