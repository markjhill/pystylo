"""Distance measures, mirroring stylo's ``dist.*`` functions.

The public entry point is :func:`distance_matrix`, which takes a documents x
features table of **relative frequencies** and returns a square distance matrix.
Delta-family measures standardise (z-score) the table internally, exactly as
stylo does, so the caller passes the same relative-frequency table regardless of
measure.

The metric core lives in :func:`distances_from_matrices`, which takes already
prepared matrices (``raw`` relative frequencies and ``z`` z-scores) so that the
supervised classifier (:mod:`pystylo.classification`) — which z-scores using the
*training* set's mean and sd — can reuse the exact same metric code.

Verified against R stylo 0.7.71 (tests/parity).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from .frequencies import zscores

# Map every accepted spelling (short key or full stylo-style name) to a
# canonical measure name.
_ALIASES = {
    "delta": "delta", "dist.delta": "delta",
    "argamon": "argamon", "dist.argamon": "argamon",
    "eder": "eder", "dist.eder": "eder",
    "eder.simple": "eder.simple", "eder_simple": "eder.simple",
    "simple": "eder.simple", "dist.simple": "eder.simple",
    "dist.eder.simple": "eder.simple",
    "wurzburg": "wurzburg", "cosinedelta": "wurzburg", "dist.wurzburg": "wurzburg",
    "cosine": "cosine", "dist.cosine": "cosine",
    "canberra": "canberra", "dist.canberra": "canberra",
    "euclidean": "euclidean", "dist.euclidean": "euclidean",
    "manhattan": "manhattan", "dist.manhattan": "manhattan",
    "minmax": "minmax", "dist.minmax": "minmax",
    "entropy": "entropy", "dist.entropy": "entropy",
}

#: Measures that run on z-scores; the rest run on raw relative frequencies.
_ZSCORE_MEASURES = frozenset({"delta", "argamon", "eder", "wurzburg"})

#: All accepted distance names (short and stylo-style).
DISTANCES = dict(_ALIASES)


def canonical_measure(measure: str) -> str:
    """Resolve a distance name to its canonical form, or raise ValueError."""
    try:
        return _ALIASES[measure]
    except KeyError:
        raise ValueError(
            f"unknown distance {measure!r}; choose from {sorted(set(_ALIASES))}"
        ) from None


def uses_zscores(measure: str) -> bool:
    """True if ``measure`` operates on z-scores rather than raw frequencies."""
    return canonical_measure(measure) in _ZSCORE_MEASURES


# --- metric cores (operate on a numpy matrix; rows = documents) -------------

def _cityblock(X: np.ndarray) -> np.ndarray:
    return squareform(pdist(X, metric="cityblock"))


def _euclidean(X: np.ndarray) -> np.ndarray:
    return squareform(pdist(X, metric="euclidean"))


def _cosine(X: np.ndarray) -> np.ndarray:
    return squareform(pdist(X, metric="cosine"))


def _eder_weights(n: int) -> np.ndarray:
    # (n+1)/n, n/n, ..., 2/n  — matches stylo dist.eder's (1 + n:1)/n
    return (1 + np.arange(n, 0, -1)) / n


def _canberra_R(X: np.ndarray) -> np.ndarray:
    """Canberra using R's convention: columns that are zero in both rows are
    excluded, and the sum is rescaled by ``n_total / n_valid`` (scipy does not
    rescale)."""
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
    return out


def _entropy(X: np.ndarray) -> np.ndarray:
    """Entropy Distance, matching stylo's ``dist.entropy``.

    stylo column-normalises ``X + 1`` over documents to a per-feature
    distribution ``A``; takes each feature's entropy ``H_f = -sum_d A log A``;
    forms ``B[d, f] = log(X[d, f] + 2) / H_f``; and returns the Manhattan
    distance between the document rows of ``B``.
    """
    col = (X + 1.0).sum(axis=0)           # per-feature column totals
    A = (X + 1.0) / col                   # each feature column sums to 1 over docs
    H = -(A * np.log(A)).sum(axis=0)      # per-feature entropy
    B = np.log(X + 2.0) / H
    return squareform(pdist(B, metric="cityblock"))


def _minmax(X: np.ndarray) -> np.ndarray:
    m = X.shape[0]
    out = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            mx = np.maximum(X[i], X[j]).sum()
            mn = np.minimum(X[i], X[j]).sum()
            out[i, j] = out[j, i] = 1.0 - (mn / mx if mx > 0 else 0.0)
    return out


def distances_from_matrices(measure: str, raw: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute a full square distance matrix from prepared matrices.

    ``raw`` is the relative-frequency matrix; ``z`` is its z-scored form. The
    Delta family uses ``z``; the simple measures use ``raw``. Returning a bare
    numpy matrix lets both the unsupervised and the supervised (training-scaled)
    paths share one implementation per metric.
    """
    key = canonical_measure(measure)
    n = raw.shape[1]
    if key == "delta":
        return _cityblock(z) / n
    if key == "argamon":
        return _euclidean(z) / n
    if key == "eder":
        return _cityblock(z * _eder_weights(z.shape[1]))
    if key == "wurzburg":
        return _cosine(z)
    if key == "cosine":
        return _cosine(raw)
    if key == "eder.simple":
        return _cityblock(np.sqrt(raw))
    if key == "euclidean":
        return _euclidean(raw)
    if key == "manhattan":
        return _cityblock(raw)
    if key == "canberra":
        return _canberra_R(raw)
    if key == "minmax":
        return _minmax(raw)
    if key == "entropy":
        return _entropy(raw)
    raise ValueError(f"unhandled measure {key!r}")  # pragma: no cover


def distance_matrix(freqs: pd.DataFrame, measure: str = "delta") -> pd.DataFrame:
    """Compute a distance matrix for ``measure`` (see :data:`DISTANCES`).

    z-scoring (for the Delta family) is done over the whole table, as in stylo's
    unsupervised analysis.
    """
    raw = freqs.values
    z = zscores(freqs).values
    mat = distances_from_matrices(measure, raw, z)
    return pd.DataFrame(mat, index=freqs.index, columns=freqs.index)
