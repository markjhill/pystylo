"""Unit tests for pronoun / stop-word deletion (stylo's delete.stop.words)."""

from __future__ import annotations

import pandas as pd
import pytest

import pystylo
from pystylo.corpus import Corpus


def test_english_pronoun_list():
    pron = pystylo.stylo_pronouns("English")
    assert len(pron) == 31
    assert "i" in pron and "themselves" in pron
    # stylo aliases share the English list.
    assert pystylo.stylo_pronouns("English.all") == pron
    assert pystylo.stylo_pronouns("English.contr") == pron


def test_unknown_language_raises():
    with pytest.raises(ValueError):
        pystylo.stylo_pronouns("Klingon")


def test_delete_from_corpus_by_lang():
    corpus = Corpus({"a_1": ["i", "saw", "him", "run"], "b_1": ["we", "walked", "home"]})
    out = pystylo.delete_stop_words(corpus, lang="English")
    assert isinstance(out, Corpus)
    assert out.texts["a_1"] == ["saw", "run"]
    assert out.texts["b_1"] == ["walked", "home"]
    # original is untouched
    assert corpus.texts["a_1"] == ["i", "saw", "him", "run"]


def test_delete_with_explicit_stop_words():
    out = pystylo.delete_stop_words(["the", "cat", "sat"], stop_words=["the"])
    assert out == ["cat", "sat"]


def test_delete_from_frequency_table_drops_columns():
    df = pd.DataFrame(
        {"the": [1.0, 2.0], "i": [0.5, 0.0], "cat": [3.0, 1.0]}, index=["d1", "d2"]
    )
    out = pystylo.delete_stop_words(df, stop_words=["i"])
    assert list(out.columns) == ["the", "cat"]


def test_requires_stop_words_or_lang():
    with pytest.raises(ValueError):
        pystylo.delete_stop_words(["a", "b"])


def test_delete_before_ngrams_matches_stylo_pipeline():
    # stylo deletes pronouns from the word stream, then builds n-grams.
    words = ["i", "saw", "the", "him", "cat"]
    kept = pystylo.delete_stop_words(words, lang="English")
    grams = pystylo.make_ngrams(kept, 2)
    assert grams == ["saw the", "the cat"]
