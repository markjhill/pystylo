"""Frequency tables, most-frequent-word selection, culling and z-scoring.

Mirrors stylo's ``make.frequency.list`` / ``make.table.of.frequencies`` and the
culling / scaling steps performed inside ``stylo()``.

Conventions verified against R stylo 0.7.71 (tests/parity):
  * the overall frequency ranking is by total raw count across the corpus, ties
    broken alphabetically (stylo's ``make.frequency.list`` order);
  * relative frequencies are expressed as percentages (count / length * 100);
  * z-scoring uses the sample sd (denominator n-1), matching R ``scale()``.

Remaining parity TODO: whether culling is applied before or after MFW selection,
and whether on the whole corpus or a designated "primary" set.
"""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Union

import pandas as pd

from .corpus import Corpus

CorpusLike = Union[Corpus, Mapping[str, list]]


def _texts(corpus: CorpusLike) -> Mapping[str, list]:
    return corpus.texts if isinstance(corpus, Corpus) else corpus


def frequency_table(corpus: CorpusLike, *, relative: bool = True) -> pd.DataFrame:
    """Build a documents x features table, columns ordered by overall corpus
    frequency (most frequent first).

    With ``relative=True`` (stylo's default) cells are per-document relative
    frequencies expressed as percentages (count / document length * 100, as
    stylo does); otherwise raw counts.
    """
    texts = _texts(corpus)
    counts = {name: Counter(toks) for name, toks in texts.items()}

    total: Counter = Counter()
    for c in counts.values():
        total.update(c)
    # Rank by total raw frequency across the corpus, ties broken alphabetically
    # (matches stylo's make.frequency.list ordering).
    ranked = sorted(total, key=lambda feat: (-total[feat], feat))

    df = (
        pd.DataFrame.from_dict(counts, orient="index")
        .reindex(columns=ranked)
        .fillna(0.0)
    )
    # Preserve the corpus document order (from_dict keeps insertion order).
    df = df.loc[list(texts.keys())]

    if relative:
        lengths = pd.Series({name: max(sum(c.values()), 1) for name, c in counts.items()})
        df = df.div(lengths, axis=0) * 100.0  # percentages, matching stylo
    return df


def select_mfw(freq_table: pd.DataFrame, mfw_min: int = 100, mfw_max: int = 100) -> pd.DataFrame:
    """Keep the MFW band from rank ``mfw_min`` to ``mfw_max`` (1-based,
    inclusive), using the column order of ``freq_table``."""
    if mfw_min < 1:
        raise ValueError("mfw_min is 1-based and must be >= 1")
    cols = freq_table.columns[mfw_min - 1 : mfw_max]
    return freq_table.loc[:, cols]


def cull(freq_table: pd.DataFrame, culling_min: float = 0, culling_max: float = 100) -> pd.DataFrame:
    """Drop features that appear in fewer than ``culling_min`` percent (or more
    than ``culling_max`` percent) of the documents.

    A culling value of 0 keeps everything; 100 keeps only features present in
    every document.
    """
    present_pct = (freq_table > 0).mean(axis=0) * 100.0
    keep = (present_pct >= culling_min) & (present_pct <= culling_max)
    return freq_table.loc[:, keep]


def zscores(freq_table: pd.DataFrame, *, ddof: int = 1) -> pd.DataFrame:
    """Standardise each feature (column) to mean 0, sd 1 — the preparation step
    for the Delta family. Matches R ``scale()`` with ``ddof=1``.

    Zero-variance columns are left centred (divided by 1) to avoid NaNs.
    """
    mu = freq_table.mean(axis=0)
    sd = freq_table.std(axis=0, ddof=ddof).replace(0.0, 1.0)
    return (freq_table - mu) / sd


def rank_features(corpus: CorpusLike) -> list:
    """Return features ranked by total raw frequency across ``corpus``, ties
    broken alphabetically — stylo's ``make.frequency.list`` order.

    Used by the supervised classifier, which (by default) builds its feature
    list from the training set alone.
    """
    texts = _texts(corpus)
    total: Counter = Counter()
    for toks in texts.values():
        total.update(toks)
    return sorted(total, key=lambda feat: (-total[feat], feat))


def table_for_features(corpus: CorpusLike, features, *, relative: bool = True) -> pd.DataFrame:
    """Build a documents x features table using the given ``features`` list and
    order (features absent from a document are 0).

    Relative frequencies are percentages of each document's full token length
    (count / length * 100), matching stylo. This is how the training and test
    sets are projected onto a shared, training-derived feature list.
    """
    texts = _texts(corpus)
    counts = {name: Counter(toks) for name, toks in texts.items()}
    df = (
        pd.DataFrame.from_dict(counts, orient="index")
        .reindex(columns=list(features))
        .fillna(0.0)
    )
    df = df.loc[list(texts.keys())]
    if relative:
        lengths = pd.Series({name: max(sum(c.values()), 1) for name, c in counts.items()})
        df = df.div(lengths, axis=0) * 100.0
    return df
