"""Contrastive ("distinctive words") analysis — stylo's ``oppose`` and the Zeta family.

Ports ``zeta.craig``, ``zeta.eder`` and ``zeta.chisquare``, plus the word-selection
stage of ``oppose()``. Following stylo, distinctiveness is measured on segment
*presence*: each set is cut into fixed-length slices, and a feature's score in a set
is the percentage of that set's slices in which the feature occurs (not its term
frequency).

The three measures all take a two-column comparison table (``primary`` and
``secondary`` presence percentages, indexed by feature):

* **Craig's Zeta** — ``(primary - secondary) / 100``; preferred/avoided beyond a
  ``threshold``.
* **Eder's Zeta** — ``(primary - secondary) / (primary + secondary)``, clipped to the
  open interval (-1, 1).
* **Chi-square Zeta** — per feature, a 1-df goodness-of-fit chi-square on the pair
  ``(primary, secondary)``; features with p < 0.05 are kept, scored by the statistic
  (stylo's home-brew variant, used for the "tuned" selection).

Conventions mirror R stylo 0.7.71.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import List, Mapping, Sequence, Tuple, Union

import pandas as pd
from scipy.stats import chi2

from .corpus import Corpus, load_corpus

CorpusLike = Union[Corpus, Mapping[str, Sequence[str]], str]

_METHOD_ALIASES = {
    "craig": "craig",
    "craig.zeta": "craig",
    "eder": "eder",
    "eder.zeta": "eder",
    "chisquare": "chisquare",
    "chisquare.zeta": "chisquare",
    "chi.square": "chisquare",
}


def _coerce(corpus: CorpusLike, **tok) -> Corpus:
    if isinstance(corpus, Corpus):
        return corpus
    if isinstance(corpus, str):
        return load_corpus(corpus, **tok)
    return Corpus({name: list(toks) for name, toks in corpus.items()})


def _slices(corpus: Corpus, length: int, overlap: int) -> List[List[str]]:
    """Cut each document into consecutive ``length``-token slices (step
    ``length - overlap``), dropping any short trailing remainder and any document
    shorter than ``length`` — matching stylo's ``make.samples`` normal sampling."""
    step = max(1, length - overlap)
    out: List[List[str]] = []
    for toks in corpus.texts.values():
        if len(toks) < length:
            continue
        n = (len(toks) - length) // step + 1
        for i in range(n):
            s = i * step
            out.append(toks[s : s + length])
    if not out:
        raise ValueError(
            f"no document is at least slice_length={length} tokens long; "
            "lower slice_length"
        )
    return out


def _presence_table(
    wordlist: Sequence[str],
    primary_slices: Sequence[Sequence[str]],
    secondary_slices: Sequence[Sequence[str]],
) -> pd.DataFrame:
    wl = list(dict.fromkeys(wordlist))  # unique, order preserved

    def pct(slices: Sequence[Sequence[str]]) -> dict:
        n = len(slices)
        sets = [set(s) for s in slices]
        return {w: sum(w in st for st in sets) / n * 100.0 for w in wl}

    comp = pd.DataFrame(
        {"primary": pd.Series(pct(primary_slices)), "secondary": pd.Series(pct(secondary_slices))}
    )
    return comp.loc[wl, ["primary", "secondary"]]


# --- Zeta measures (operate on a comparison table) -------------------------------

def zeta_craig(comparison: pd.DataFrame, threshold: float = 0.1) -> Tuple[pd.Series, pd.Series]:
    """Craig's Zeta. Returns ``(preferred, avoided)`` score Series."""
    diff = (comparison["primary"] - comparison["secondary"]) / 100.0
    preferred = diff[diff > threshold].sort_values(ascending=False)
    avoided = diff[diff < -threshold].sort_values()
    return preferred, avoided


def zeta_eder(comparison: pd.DataFrame, threshold: float = 0.1) -> Tuple[pd.Series, pd.Series]:
    """Eder's Zeta. Returns ``(preferred, avoided)`` score Series."""
    denom = comparison["primary"] + comparison["secondary"]
    diff = (comparison["primary"] - comparison["secondary"]) / denom.where(denom != 0)
    diff = diff.dropna()
    diff = diff[(diff > -1) & (diff < 1)]
    preferred = diff[diff > threshold].sort_values(ascending=False)
    avoided = diff[diff < -threshold].sort_values()
    return preferred, avoided


def zeta_chisquare(comparison: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Chi-square Zeta (stylo's home-brew variant). Returns ``(preferred, avoided)``
    Series of chi-square statistics for features significant at p < 0.05,
    sorted by statistic (descending)."""
    a = comparison["primary"]
    b = comparison["secondary"]
    diff = a - b

    def scored(idx) -> pd.Series:
        aa = a[idx]
        bb = b[idx]
        denom = (aa + bb).where((aa + bb) != 0)
        stat = ((aa - bb) ** 2) / denom
        stat = stat.dropna()
        p = pd.Series(chi2.sf(stat.to_numpy(), 1), index=stat.index)
        keep = p[p < 0.05].index
        return stat[keep].sort_values(ascending=False)

    preferred = scored(diff[diff > 0].index)
    avoided = scored(diff[diff < 0].index)
    return preferred, avoided


@dataclass
class OpposeResult:
    """Result of :func:`oppose`.

    ``words_preferred`` / ``words_avoided`` are feature->score Series (words the
    primary set uses markedly more / less than the secondary set). ``comparison``
    is the two-column presence table the scores were computed from.
    """

    words_preferred: pd.Series
    words_avoided: pd.Series
    comparison: pd.DataFrame
    method: str

    @property
    def preferred(self) -> List[str]:
        return list(self.words_preferred.index)

    @property
    def avoided(self) -> List[str]:
        return list(self.words_avoided.index)


def oppose(
    primary: CorpusLike,
    secondary: CorpusLike,
    *,
    method: str = "craig",
    slice_length: int = 3000,
    slice_overlap: int = 0,
    rare_threshold: int = 2,
    zeta_threshold: float = 0.1,
    **tok,
) -> OpposeResult:
    """Find features the ``primary`` set prefers or avoids relative to ``secondary``
    — stylo's ``oppose()`` word-selection stage.

    ``primary`` / ``secondary`` are a :class:`~pystylo.corpus.Corpus`, a
    ``{name: tokens}`` mapping, or a directory path (loaded with the ``**tok``
    tokeniser options). Each set is cut into ``slice_length``-token slices; a feature's
    score is the percentage of slices containing it. Only features whose total raw
    count across both sets exceeds ``rare_threshold`` are considered.

    ``method`` is ``"craig"``, ``"eder"`` or ``"chisquare"`` (the stylo
    ``oppose.method`` names ``"craig.zeta"`` etc. are also accepted). ``zeta_threshold``
    is the Craig/Eder filter (ignored by chi-square).
    """
    key = _METHOD_ALIASES.get(method.lower())
    if key is None:
        raise ValueError(f"method must be one of craig, eder, chisquare; got {method!r}")

    prim = _coerce(primary, **tok)
    sec = _coerce(secondary, **tok)

    total: Counter = Counter()
    for toks in prim.texts.values():
        total.update(toks)
    for toks in sec.texts.values():
        total.update(toks)
    wordlist = [w for w, c in total.items() if c > rare_threshold]
    if not wordlist:
        raise ValueError(f"no feature occurs more than rare_threshold={rare_threshold} times")

    comparison = _presence_table(
        wordlist,
        _slices(prim, slice_length, slice_overlap),
        _slices(sec, slice_length, slice_overlap),
    )
    comparison = comparison[comparison.sum(axis=1) != 0]

    if key == "craig":
        preferred, avoided = zeta_craig(comparison, zeta_threshold)
    elif key == "eder":
        preferred, avoided = zeta_eder(comparison, zeta_threshold)
    else:
        preferred, avoided = zeta_chisquare(comparison)

    return OpposeResult(preferred, avoided, comparison, key)
