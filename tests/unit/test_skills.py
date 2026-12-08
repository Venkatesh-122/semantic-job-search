import pytest

from jobsearch.text.skills import extract_skills, normalize_skill


def test_extracts_canonical_skills_through_aliases():
    text = "Ship services in Python and Golang on K8s with Postgres, AWS and CI/CD. Some ML exposure."
    assert extract_skills(text) == [
        "aws", "ci/cd", "go", "kubernetes", "machine learning", "postgresql", "python",
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Strong JavaScript skills", ["javascript"]),  # not "java"
        ("Backend in Node.js", ["node.js"]),  # not "javascript" via "js"
        ("Build HTML emails", ["html"]),  # not "machine learning" via "ml"
        ("C++ and C# services", ["c#", "c++"]),  # not "c"
        ("You will react to incidents and excel at it", []),  # English, not skills
        ("A real go-getter", []),  # bare "go" is never matched
        ("Frontend in React, mobile in Swift", ["react", "swift"]),  # capitalized: technology
    ],
)
def test_matches_whole_skills_only(text, expected):
    assert extract_skills(text) == expected


def test_normalize_skill_maps_aliases_and_keeps_unknown_skills():
    raw = ["K8s", " Postgres ", "React", "sklearn", "Prompt  Engineering"]
    assert [normalize_skill(s) for s in raw] == [
        "kubernetes", "postgresql", "react", "scikit-learn", "prompt engineering",
    ]
