import pytest

from jobsearch.text.cleaning import clean_description, clean_field


def test_strips_tags_and_keeps_paragraph_and_list_breaks():
    raw = (
        "<div><h2>About</h2><p>We build <b>data</b>&nbsp;tools &amp; APIs.</p>"
        "<ul><li>Python</li><li>SQL</li></ul></div>"
    )
    assert clean_description(raw) == "About\nWe build data tools & APIs.\nPython\nSQL"


def test_drops_script_and_style_contents():
    raw = "<style>.x { color: red }</style><p>Hello</p><script>alert(1)</script>"
    assert clean_description(raw) == "Hello"


def test_decodes_html_that_was_escaped_twice():
    assert clean_description("&lt;p&gt;R&amp;amp;D role&lt;/p&gt;") == "R&D role"


def test_leaves_plain_text_with_angle_brackets_alone():
    assert clean_description("Salary <5 LPA & 2+ yrs") == "Salary <5 LPA & 2+ yrs"


def test_normalizes_unicode_and_whitespace_in_single_line_fields():
    # non-breaking space, tabs, zero-width space, "ﬁ" ligature, full-width letters
    raw = "Senior  Data\t\tEngineer\u200b ﬁnance  ＡＩ"
    assert clean_field(raw) == "Senior Data Engineer finance AI"


@pytest.mark.parametrize("value", [None, "", "   \n\t", "<p> </p><br/>"])
def test_empty_input_gives_empty_string(value):
    assert clean_description(value) == ""
