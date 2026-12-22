"""delete_markup mirrors stylo's delete.markup (verified against R stylo 0.7.71)."""
import re

import pytest

from pystylo import delete_markup, tokenize

XML = (
    "<teiHeader>\n<title>metadata we do not want</title>\n</teiHeader>\n"
    "<text>\n<head>Chapter One</head>\n<speaker>HAMLET</speaker>\n"
    "To be <note>editorial aside</note> or not to be.\n</text>\n"
)
HTML = (
    "<html><head><title>page title</title></head>\n<body>\n"
    '<p>Hello <a href="http://x">clickable link</a> world</p>\n</body></html>\n'
)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def test_plain_is_unchanged():
    assert delete_markup(XML, "plain") == XML
    assert delete_markup(XML) == XML  # default


def test_unknown_type_raises():
    with pytest.raises(ValueError):
        delete_markup(XML, "markdown")


def test_xml_drops_header_and_tags_keeps_head_and_speaker():
    # plain xml: teiHeader gone, <note> content gone, but <head>/<speaker>
    # *content* kept; all tags stripped.
    out = norm(delete_markup(XML, "xml"))
    assert out == "Chapter One HAMLET To be or not to be."
    assert "<" not in out and "metadata" not in out and "editorial" not in out


def test_xml_drama_removes_speaker():
    out = norm(delete_markup(XML, "xml.drama"))
    assert out == "Chapter One To be or not to be."
    assert "HAMLET" not in out


def test_xml_notitles_removes_head_and_speaker():
    out = norm(delete_markup(XML, "xml.notitles"))
    assert out == "To be or not to be."
    assert "Chapter" not in out and "HAMLET" not in out


def test_html_drops_preamble_and_anchor():
    out = norm(delete_markup(HTML, "html"))
    assert out == "Hello world"
    assert "title" not in out and "clickable" not in out


def test_markup_flows_through_tokenize():
    toks = tokenize(XML, markup="xml.notitles", lang="English")
    assert "chapter" not in toks and "hamlet" not in toks and "metadata" not in toks
    assert toks == ["to", "be", "or", "not", "to", "be"]
