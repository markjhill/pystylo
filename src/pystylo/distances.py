"""Distance measures, mirroring stylo's ``dist.*`` functions.

Each function takes a documents x features table of **relative frequencies**
(as produced by :func:`pystylo.frequencies.frequency_table` + MFW selection)
and returns a square ``pandas.DataFrame`` distance matrix. Measures that are
defined on standardised data z-score the table internally, exactly as stylo
does, so the caller always passes the same relative-frequency table regardless
of measure.

Parity TODOs (confirm against R stylo in tests/parity): the exact scaling of
Argamon's and Eder's Delta, and Eder's rank weights.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from .frequencies import zscores


def _square(condensed_or_full, index) -> pd.DataFrame:
    mat = squareform(condensed_or_full) if condensed_or_full.ndim == 1 else condensed_or_full
    return pd.DataFrame(mat, index=index, columns=index)


# --- Delta family (operate on z-scores) ------------------------------------

def dist_delta(freqs: pd.DataFrame) -> pd.DataFrame:
    """Classic (Burrows's) Delta: mean absolute difference of z-scores."""
    z = zscores(freqs)
    d = pdist(z.values, metric="cityblock") / z.shape[1]
    return _square(d, freqs.index)


def dist_argamon(freqs: pd.DataFrame) -> pd.DataFrame:
    """Argamon's Quadratic Delta: Euclidean distance on z-scores, divided by the
    number of features (matches stylo ``dist.argamon``)."""
    z = zscores(freqs)
    d = pdist(z.values, metric="euclidean") / z.shape[1]
    return _square(d, freqs.index)


def dist_eder(freqs: pd.DataFrame) -> pd.DataFrame:
    """Eder's Delta: z-scores with rank weights, then Manhattan distance.

    Matches stylo ``dist.eder``: column j (1-based, most frequent first) is
    weighted by ``(1 + (n - j + 1)) / n``, and the distances are *not* divided
    by the number of features.
    """
    z = zscores(freqs)
    n = z.shape[1]
    weights = (1 + np.arange(n, 0, -1)) / n  # (n+1)/n, n/n, ..., 2/n
    zw = z.values * weights
    d = pdist(zw, metric="cityblock")
    return _square(d, freqs.index)


def dist_wurzburg(freqs: pd.DataFrame) -> pd.DataFrame:
    """Cosine Delta (a.k.a. Wurzburg Delta): cosine distance on z-scores."""
    z = zscores(freqs)
    d = pdist(z.values, metric="cosine")
    return _square(d, freqs.index)


# --- Measures on relative frequencies --------------------------------------

def dist_eder_simple(freqs: pd.DataFrame) -> pd.DataFrame:
    """Eder's Simple Delta: Manhattan distance on sqrt of relative freqs."""
    d = pdist(np.sqrt(freqs.values), metric="cityblock")
    return _square(d, freqs.index)


def dist_cosine(freqs: pd.DataFrame) -> pd.DataFrame:
    """Cosine distance on relative frequencies."""
    d = pdist(freqs.values, metric="cosine")
    return _square(d, freqs.index)


def dist_canberra(freqs: pd.DataFrame) -> pd.DataFrame:
    """Canberra distance on relative frequencies, using R's convention.

    R's ``dist(method="canberra")`` (which stylo relies on) excludes columns
    that are zero in both documents and then rescales the sum by
    ``n_total / n_valid``. scipy does not rescale, so we replicate R's behaviour
    explicitly.
    """
    X = freqs.values
    m, n = X.shape
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            denom = np.abs(X[i]) + np.abs(X[j])
            valid = denom > 0
            n_valid = int(valid.sum())
            if n_valid == 0:
                continue
            terms = np.abs(X[i][valid] - X[j][valid]) / denom[valid]
            out[i, j] = out[j, i] = terms.sum() * (n / n_valid)
    return _square(out, freqs.index)


def dist_euclidean(freqs: pd.DataFrame) -> pd.DataFrame:
    """Euclidean distance on relative frequencies."""
    d = pdist(freqs.values, metric="euclidean")
    return _square(d, freqs.index)


def dist_manhattan(freqs: pd.DataFrame) -> pd.DataFrame:
    """Manhattan (city-block) distance on relative frequencies."""
    d = pdist(freqs.values, metric="cityblock")
    return _square(d, freqs.index)


def dist_minmax(freqs: pd.DataFrame) -> pd.DataFrame:
    """Min-max (Ruzicka) distance: 1 - sum(min)/sum(max) over features."""
    X = freqs.values
    m = X.shape[0]
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            mx = np.maximum(X[i], X[j]).sum()
            mn = np.minimum(X[i], X[j]).sum()
            dist = 1.0 - (mn / mx if mx > 0 else 0.0)
            out[i, j] = out[j, i] = dist
    return _square(out, freqs.index)


#: Accepts both the short pystylo key and the full stylo-style ``dist.*`` name.
DISTANCES = {
    "delta": dist_delta,
    "dist.delta": dist_delta,
    "argamon": dist_argamon,
    "dist.argamon": dist_argamon,
    "eder": dist_eder,
    "dist.eder": dist_eder,
    "eder.simple": dist_eder_simple,
    "eder_simple": dist_eder_simple,
    "dist.eder.simple": dist_eder_simple,
    "wurzburg": dist_wurzburg,
    "cosinedelta": dist_wurzburg,
    "dist.wurzburg": dist_wurzburg,
    "cosine": dist_cosine,
    "dist.cosine": dist_cosine,
    "canberra": dist_canberra,
    "dist.canberra": dist_canberra,
    "euclidean": dist_euclidean,
    "dist.euclidean": dist_euclidean,
    "manhattan": dist_manhattan,
    "dist.manhattan": dist_manhattan,
    "minmax": dist_minmax,
    "dist.minmax": dist_minmax,
}


def distance_matrix(freqs: pd.DataFrame, measure: str = "delta") -> pd.DataFrame:
    """Compute a distance matrix for ``measure`` (see :data:`DISTANCES`)."""
    try:
        func = DISTANCES[measure]
    except KeyError:
        valid = sorted(set(DISTANCES))
        raise ValueError(f"unknown distance {measure!r}; choose from {valid}") from None
    return func(freqs)
