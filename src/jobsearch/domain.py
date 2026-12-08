"""The cleaned job record that flows from the loader through hashing, chunking and upsert."""

from dataclasses import dataclass
from datetime import datetime

from jobsearch.text.normalize import dedup_key, normalize_location


@dataclass(frozen=True, slots=True)
class CleanJob:
    source: str
    external_id: str
    title: str
    company: str
    location: str
    work_mode: str
    description: str
    posted_at: datetime  # timezone-aware
    skills: tuple[str, ...] = ()
    experience_min: int | None = None
    experience_max: int | None = None
    salary_min: int | None = None
    salary_max: int | None = None
    currency: str | None = None

    def __post_init__(self) -> None:
        # Sorted and unique, so the same skills in another order hash and embed identically.
        object.__setattr__(self, "skills", tuple(sorted(set(self.skills))))

    @property
    def location_norm(self) -> str:
        return normalize_location(self.location)

    @property
    def dedup_key(self) -> str:
        return dedup_key(self.title, self.company, self.location)
