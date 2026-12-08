"""Dictionary-based skill extraction and canonical skill names.

Precision over recall: a false skill inflates the personalization score of the wrong job.
A production system would use a maintained taxonomy (e.g. ESCO) or a trained tagger.
"""

import re

from jobsearch.text.cleaning import collapse_whitespace

# canonical name -> aliases, matched case-insensitively
SKILLS: dict[str, tuple[str, ...]] = {
    "python": ("python",),
    "java": ("java",),
    "javascript": ("javascript", "js", "ecmascript"),
    "typescript": ("typescript",),
    "go": ("golang",),  # bare "go" is too common an English word to match in prose
    "c++": ("c++", "cpp"),
    "c#": ("c#", "csharp"),
    "scala": ("scala",),
    "kotlin": ("kotlin",),
    "sql": ("sql",),
    "postgresql": ("postgresql", "postgres"),
    "mysql": ("mysql",),
    "mongodb": ("mongodb", "mongo"),
    "redis": ("redis",),
    "elasticsearch": ("elasticsearch", "elastic search"),
    "kafka": ("kafka", "apache kafka"),
    "spark": ("spark", "apache spark", "pyspark"),
    "airflow": ("airflow", "apache airflow"),
    "dbt": ("dbt",),
    "snowflake": ("snowflake",),
    "bigquery": ("bigquery",),
    "aws": ("aws", "amazon web services"),
    "gcp": ("gcp", "google cloud"),
    "azure": ("azure",),
    "docker": ("docker",),
    "kubernetes": ("kubernetes", "k8s"),
    "terraform": ("terraform",),
    "ci/cd": ("ci/cd", "cicd"),
    "linux": ("linux",),
    "git": ("git",),
    "html": ("html", "html5"),
    "css": ("css", "css3"),
    "react": ("react.js", "reactjs", "react native"),
    "node.js": ("node.js", "nodejs"),
    "django": ("django",),
    "flask": ("flask",),
    "fastapi": ("fastapi",),
    "spring boot": ("spring boot",),
    "graphql": ("graphql",),
    "rest api": ("rest api", "rest apis", "restful"),
    "machine learning": ("machine learning", "ml"),
    "deep learning": ("deep learning",),
    "nlp": ("nlp", "natural language processing"),
    "llm": ("llm", "llms", "large language model", "large language models"),
    "pytorch": ("pytorch",),
    "tensorflow": ("tensorflow",),
    "scikit-learn": ("scikit-learn", "sklearn"),
    "pandas": ("pandas",),
    "statistics": ("statistics",),
    "a/b testing": ("a/b testing", "ab testing"),
    "tableau": ("tableau",),
    "power bi": ("power bi", "powerbi"),
    "excel": ("microsoft excel", "ms excel", "advanced excel"),
    "figma": ("figma",),
    "selenium": ("selenium",),
    "android": ("android",),
    "ios": ("ios",),
    "flutter": ("flutter",),
}

# Skills that are also ordinary English words: matched only with this exact casing, so
# "React and Swift" counts but "react to incidents" does not.
CASE_SENSITIVE_SKILLS: dict[str, tuple[str, ...]] = {
    "react": ("React",),
    "swift": ("Swift",),
    "rust": ("Rust",),
}


def _compile(aliases: list[str], flags: int) -> re.Pattern[str]:
    # Longest alias first, so "react native" wins over "react" and "node.js" over "js".
    alternation = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    # Not preceded by a word character, "+", "#" or "." ("ml" in "html", "js" in "node.js");
    # not followed by a word character, "+" or "#" ("java" in "javascript", "c" in "c++").
    return re.compile(rf"(?<![\w+#.])(?:{alternation})(?![\w+#])", flags)


_ALIAS_TO_SKILL = {a.casefold(): skill for skill, aliases in SKILLS.items() for a in aliases}
_EXACT_ALIAS_TO_SKILL = {a: skill for skill, aliases in CASE_SENSITIVE_SKILLS.items() for a in aliases}
_ANY_ALIAS_TO_SKILL = _ALIAS_TO_SKILL | {a.casefold(): s for a, s in _EXACT_ALIAS_TO_SKILL.items()}

_FOLDED_PATTERN = _compile(list(_ALIAS_TO_SKILL), re.IGNORECASE)
_EXACT_PATTERN = _compile(list(_EXACT_ALIAS_TO_SKILL), 0)


def normalize_skill(raw: str) -> str:
    """Canonical name for a skill given by a feed or a user ("K8s" -> "kubernetes").
    Unknown skills are kept, lowercased, so profiles can still match them exactly."""
    key = collapse_whitespace(raw).casefold()
    return _ANY_ALIAS_TO_SKILL.get(key, key)


def extract_skills(text: str) -> list[str]:
    """Sorted canonical skills mentioned in `text`."""
    found = {_ALIAS_TO_SKILL[m.group(0).casefold()] for m in _FOLDED_PATTERN.finditer(text)}
    found |= {_EXACT_ALIAS_TO_SKILL[m.group(0)] for m in _EXACT_PATTERN.finditer(text)}
    return sorted(found)
