"""Normalization for matching. The dedup key and the location filter compare these forms,
never the raw text. Display always uses the original, cleaned text."""

import re
import unicodedata

# Punctuation becomes a space. "+" and "#" survive so "C++", "C#" and "C" stay distinct.
_PUNCTUATION = re.compile(r"[^\w\s+#]")

# Only unambiguous abbreviations. Each one merges postings, and a wrong merge hides a real job.
_TITLE_ABBREVIATIONS = {
    "sr": "senior",
    "snr": "senior",
    "jr": "junior",
    "mgr": "manager",
    "assoc": "associate",
}

# Stripped from the end of company names: "Acme Pvt. Ltd." and "ACME" are one employer.
# "company" is deliberately absent: "The Boring Company" is not "The Boring".
_LEGAL_SUFFIXES = frozenset(
    {"inc", "incorporated", "llc", "ltd", "limited", "pvt", "private", "corp",
     "corporation", "co", "gmbh", "plc", "llp", "ag", "bv", "pte"}
)

_LOCATION_ALIASES = {
    "bengaluru": "bangalore",
    "gurugram": "gurgaon",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "new delhi": "delhi",
    "nyc": "new york",
    "new york city": "new york",
    "sf": "san francisco",
}
_REMOTE = frozenset({"remote", "anywhere", "work from home", "wfh", "fully remote"})

# "Bengaluru, Karnataka, India" / "Remote - India" / "Gurugram (Hybrid)": the city comes first.
_LOCATION_PARTS = re.compile(r"[,(/|;]|\s-\s")


def normalize_key(text: str) -> str:
    """Casefold, strip accents, turn punctuation into spaces, collapse whitespace."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # Zürich -> zurich
    text = text.replace("&", " and ")
    return " ".join(_PUNCTUATION.sub(" ", text).split())


def normalize_title(title: str) -> str:
    return " ".join(_TITLE_ABBREVIATIONS.get(w, w) for w in normalize_key(title).split())


def normalize_company(company: str) -> str:
    words = normalize_key(company).split()
    while len(words) > 1 and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def normalize_location(location: str) -> str:
    """City-level key used by the dedup key, the location filter and the re-ranker."""
    parts = [normalize_key(p) for p in _LOCATION_PARTS.split(location)]
    key = next((p for p in parts if p), "")
    if key in _REMOTE or key.startswith("remote "):
        return "remote"
    return _LOCATION_ALIASES.get(key, key)


_ALIAS_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in sorted(_LOCATION_ALIASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def expand_location_aliases(query: str) -> str:
    """Append the canonical city for every alias in a search query: "jobs in Bengaluru" ->
    "jobs in Bengaluru bangalore". search_tsv holds the canonical city (location_norm), so
    the query matches however the posting spelled it. Keyword search ORs terms, so adding
    one never removes a match."""
    extra = {_LOCATION_ALIASES[m.group(1).casefold()] for m in _ALIAS_PATTERN.finditer(query)}
    return " ".join([query, *sorted(extra)]) if extra else query


def dedup_key(title: str, company: str, location: str) -> str:
    """Two postings with the same key are the same job (the spec's title+company+location)."""
    return "|".join(
        (normalize_title(title), normalize_company(company), normalize_location(location))
    )
