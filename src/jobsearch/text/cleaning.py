"""Turn feed text (often HTML, sometimes escaped twice) into clean plain text."""

import re
import unicodedata
import warnings

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

# bs4 warns when a description looks like a URL or file name; for us it's just text.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)

# Tags that end a line. Without this, "<li>Python</li><li>SQL</li>" becomes "PythonSQL",
# a word that matches nothing in either full-text or vector search.
_BLOCK_TAGS = [
    "address", "article", "aside", "blockquote", "dd", "div", "dl", "dt", "footer",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "ol", "p", "pre",
    "section", "table", "td", "th", "tr", "ul",
]
_DROP_TAGS = ["script", "style", "noscript", "template", "head"]

# Zero-width characters and soft hyphens: invisible, but they split words for the tokenizer.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)

_LOOKS_LIKE_HTML = re.compile(r"</?[a-zA-Z][^>]*>|&[a-zA-Z]+;|&#x?[0-9a-fA-F]+;")
# Some feeds escape their HTML twice ("&lt;p&gt;"): one pass yields "<p>", the next strips it.
_MAX_HTML_PASSES = 2


def normalize_unicode(text: str) -> str:
    """NFKC folds look-alikes into plain characters: ligatures ("ﬁ" -> "fi"), full-width
    letters ("ＡＩ" -> "AI"), non-breaking spaces. Invisible characters are removed."""
    return unicodedata.normalize("NFKC", text).translate(_INVISIBLE)


def collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _html_to_text(markup: str) -> str:
    soup = BeautifulSoup(markup, "html.parser")
    for tag in soup(_DROP_TAGS):
        tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.insert_after("\n")
    return soup.get_text()  # also decodes entities: &amp; -> &, &nbsp; -> U+00A0


def clean_description(value: str | None) -> str:
    """Plain text with one line per paragraph or list item, and no blank lines."""
    if not value:
        return ""
    text = value
    for _ in range(_MAX_HTML_PASSES):
        if not _LOOKS_LIKE_HTML.search(text):
            break  # plain text such as "salary <5 LPA & bonus" is left alone
        text = _html_to_text(text)
    text = normalize_unicode(text)
    lines = (collapse_whitespace(line) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def clean_field(value: str | None) -> str:
    """Single-line fields (title, company, location): same cleaning, folded onto one line."""
    return collapse_whitespace(clean_description(value))
