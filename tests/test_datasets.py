"""Bundled datasets: load_galbraith / load_lee / load_novels."""
import pandas as pd

import pystylo
from pystylo.corpus import Corpus


def test_load_galbraith():
    g = pystylo.load_galbraith()
    assert isinstance(g, pd.DataFrame)
    assert g.shape == (26, 3000)
    # numeric frequency table, no missing values
    assert g.to_numpy().dtype.kind == "f"
    assert not g.isna().any().any()


def test_load_lee():
    l = pystylo.load_lee()
    assert isinstance(l, pd.DataFrame)
    assert l.shape == (28, 3000)
    assert l.to_numpy().dtype.kind == "f"


def test_load_novels_mapping():
    nv = pystylo.load_novels()
    assert isinstance(nv, dict)
    assert len(nv) == 9
    assert "Austen_Emma" in nv
    assert all(isinstance(v, str) and v.strip() for v in nv.values())
    assert nv["Austen_Pride"].startswith("PRIDE AND PREJUDICE")


def test_load_novels_as_corpus():
    cp = pystylo.load_novels(as_corpus=True)
    assert isinstance(cp, Corpus)
    assert len(cp.texts) == 9
    # tokenised to non-empty token lists
    assert all(len(toks) > 100 for toks in cp.texts.values())
