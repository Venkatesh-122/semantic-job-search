"""Hard filters, applied inside both retrievers so each returns its best *eligible* jobs."""

from dataclasses import dataclass

from jobsearch.text.normalize import normalize_location


@dataclass(frozen=True)
class SearchFilters:
    location: str | None = None  # any spelling: "Bengaluru, India" matches "Bangalore"
    work_mode: str | None = None  # remote | hybrid | onsite
    experience_min: int | None = None  # the candidate's years; jobs whose range overlaps it
    experience_max: int | None = None
    salary_min: int | None = None  # jobs whose band reaches at least this much
    currency: str = "INR"  # salaries are only comparable within one currency

    def __post_init__(self) -> None:
        if (
            self.experience_min is not None
            and self.experience_max is not None
            and self.experience_min > self.experience_max
        ):
            raise ValueError("experience_min must not exceed experience_max")

    def to_sql(self, alias: str = "j") -> tuple[str, dict]:
        """A WHERE fragment and its parameters. Expired jobs are always excluded."""
        clauses = [f"{alias}.status = 'active'"]  # also what lets the partial GIN index apply
        params: dict = {}
        if self.location:
            clauses.append(f"{alias}.location_norm = :f_location")
            params["f_location"] = normalize_location(self.location)
        if self.work_mode:
            clauses.append(f"{alias}.work_mode = :f_work_mode")
            params["f_work_mode"] = self.work_mode
        # Unknown experience passes (most postings omit it); a stated range must overlap.
        if self.experience_min is not None:
            clauses.append(f"({alias}.experience_max IS NULL OR {alias}.experience_max >= :f_exp_min)")
            params["f_exp_min"] = self.experience_min
        if self.experience_max is not None:
            clauses.append(f"({alias}.experience_min IS NULL OR {alias}.experience_min <= :f_exp_max)")
            params["f_exp_max"] = self.experience_max
        # Unknown salary fails: the user asked for a guarantee we can't give.
        if self.salary_min is not None:
            clauses.append(f"{alias}.salary_max >= :f_salary_min AND {alias}.currency = :f_currency")
            params["f_salary_min"] = self.salary_min
            params["f_currency"] = self.currency.upper()
        return " AND ".join(clauses), params
