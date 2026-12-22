"""Bundled example datasets, ported from R stylo.

Three datasets ship with pystylo, mirroring R stylo's ``galbraith``, ``lee`` and
``novels``:

* :func:`load_galbraith` / :func:`load_lee` return **frequency tables** (documents
  x most-frequent-word relative frequencies) as :class:`pandas.DataFrame`. These are
  derived data (numbers only), redistributed from stylo under GPL-3.
* :func:`load_novels` returns nine **public-domain novels** (Austen and the Brontës)
  as raw texts, or as a :class:`~pystylo.corpus.Corpus`.

See ``src/pystylo/data/README.md`` for provenance and licensing.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, Union

import pandas as pd

from .corpus import Corpus, corpus_from_texts

_DATA = Path(__file__).resolve().parent / "data"


def _load_freq_table(name: str) -> pd.DataFrame:
    path = _DATA / f"{name}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"bundled dataset {name!r} not found at {path}")
    return pd.read_csv(path, index_col=0)


def load_galbraith() -> pd.DataFrame:
    """The ``galbraith`` frequency table (26 texts x 3000 MFW), from stylo.

    Relative frequencies of the 3000 most frequent words across a set of novels
    used in the "Cuckoo's Calling" (Robert Galbraith / J. K. Rowling) authorship
    case. Rows are documents (``author_title``); columns are words.
    """
    return _load_freq_table("galbraith")


def load_lee() -> pd.DataFrame:
    """The ``lee`` frequency table (28 texts x 3000 MFW), from stylo.

    Relative frequencies for the Harper Lee / *Go Set a Watchman* authorship case.
    Rows are documents (``author_title``); columns are words.
    """
    return _load_freq_table("lee")


def load_novels(as_corpus: bool = False) -> Union[Dict[str, str], Corpus]:
    """The ``novels`` example corpus: nine public-domain novels by Jane Austen and
    the Brontë sisters, from stylo.

    Returns a ``{name: raw_text}`` mapping by default, or a tokenised
    :class:`~pystylo.corpus.Corpus` when ``as_corpus=True``.
    """
    novels_dir = _DATA / "novels"
    texts: Dict[str, str] = {}
    for path in sorted(novels_dir.glob("*.txt.gz")):
        name = path.name[: -len(".txt.gz")]
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            texts[name] = fh.read()
    if not texts:
        raise FileNotFoundError(f"bundled 'novels' texts not found in {novels_dir}")
    if as_corpus:
        return corpus_from_texts(texts)
    return texts
