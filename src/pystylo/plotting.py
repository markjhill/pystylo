"""Visual outputs for stylometric results: a cluster-analysis dendrogram and
PCA / MDS scatter plots, matching the kinds of figures stylo produces.

matplotlib is imported lazily so that importing pystylo does not require it;
install it (or ``pip install pystylo[gui]``) to use these functions.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from .frequencies import zscores


def _classes(names) -> List[str]:
    return [str(n).split("_", 1)[0] for n in names]


def _class_colors(names):
    classes = _classes(names)
    import matplotlib.pyplot as plt

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    uniq = sorted(set(classes))
    cmap = {c: palette[i % len(palette)] for i, c in enumerate(uniq)}
    return [cmap[c] for c in classes], cmap


def _as_condensed(distance_table: pd.DataFrame) -> np.ndarray:
    D = distance_table.values
    D = (D + D.T) / 2.0          # enforce symmetry
    np.fill_diagonal(D, 0.0)
    return squareform(D, checks=False)


def plot_dendrogram(distance_table: pd.DataFrame, *, method: str = "average", ax=None):
    """Cluster-analysis dendrogram from a distance matrix (stylo's default CA).

    ``method`` is the hierarchical-clustering linkage (e.g. ``"average"`` /
    UPGMA, ``"complete"``, ``"ward"``).
    """
    import matplotlib.pyplot as plt

    if distance_table.shape[0] < 2:
        raise ValueError("need at least 2 samples to build a dendrogram")
    Z = linkage(_as_condensed(distance_table), method=method)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, max(3.0, 0.35 * distance_table.shape[0])))
    dendrogram(Z, labels=list(distance_table.index), orientation="right", ax=ax)
    ax.set_title(f"Cluster analysis ({method} linkage)")
    ax.set_xlabel("distance")
    ax.figure.tight_layout()
    return ax.figure


def plot_pca(freq_table: pd.DataFrame, *, standardize: bool = True, ax=None):
    """PCA scatter (PC1 vs PC2) of the most-frequent-words table, points
    coloured and labelled by sample class."""
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    if freq_table.shape[0] < 2 or freq_table.shape[1] < 2:
        raise ValueError("need at least 2 samples and 2 features for PCA")
    X = zscores(freq_table).values if standardize else freq_table.values
    coords = PCA(n_components=2).fit_transform(X)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    colors, cmap = _class_colors(freq_table.index)
    ax.scatter(coords[:, 0], coords[:, 1], c=colors)
    for (x, y), name in zip(coords, freq_table.index):
        ax.annotate(str(name), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Principal component analysis")
    _legend(ax, cmap)
    ax.figure.tight_layout()
    return ax.figure


def plot_mds(distance_table: pd.DataFrame, *, ax=None):
    """Classical (Torgerson) MDS scatter from a precomputed distance matrix,
    coloured by sample class.

    Implemented directly via double-centering + eigendecomposition so the result
    is deterministic and independent of scikit-learn's changing MDS API.
    """
    import matplotlib.pyplot as plt

    if distance_table.shape[0] < 2:
        raise ValueError("need at least 2 samples for MDS")
    D = distance_table.values
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    top = np.argsort(vals)[::-1][:2]
    coords = vecs[:, top] * np.sqrt(np.clip(vals[top], 0.0, None))
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    colors, cmap = _class_colors(distance_table.index)
    ax.scatter(coords[:, 0], coords[:, 1], c=colors)
    for (x, y), name in zip(coords, distance_table.index):
        ax.annotate(str(name), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
    ax.set_title("Multidimensional scaling")
    _legend(ax, cmap)
    ax.figure.tight_layout()
    return ax.figure


def _legend(ax, cmap):
    import matplotlib.patches as mpatches

    if len(cmap) > 1:
        handles = [mpatches.Patch(color=c, label=k) for k, c in cmap.items()]
        ax.legend(handles=handles, fontsize=8, title="class")


def plot_cv_accuracy(cv_result, *, ax=None):
    """Plot cross-validation accuracy against the MFW band.

    Takes a :class:`pystylo.CVResult`. Marks the best-performing MFW setting.
    """
    import matplotlib.pyplot as plt

    acc = cv_result.accuracy
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(acc.index), acc.values * 100.0, marker="o", color="C0")
    best = cv_result.best_mfw
    ax.axvline(best, ls="--", color="0.6", lw=1)
    ax.set_xlabel("most frequent words (MFW)")
    ax.set_ylabel("cross-validation accuracy (%)")
    ax.set_ylim(-2, 102)
    ax.set_title(
        f"{cv_result.method.upper()} cross-validation "
        f"(best {best} MFW, {cv_result.best_accuracy * 100:.1f}%)"
    )
    ax.figure.tight_layout()
    return ax.figure
