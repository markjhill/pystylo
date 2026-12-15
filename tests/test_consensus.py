import os

import matplotlib

matplotlib.use("Agg")

import pytest
from matplotlib.figure import Figure

from pystylo import bootstrap_consensus, plot_bct
from pystylo.consensus import majority_consensus

CORPUS = os.path.join(os.path.dirname(__file__), "parity", "corpus")

AB = frozenset({"A", "B"})
AC = frozenset({"A", "C"})
BC = frozenset({"B", "C"})


def test_majority_consensus_keeps_clade_above_strength():
    trees = [{AB}, {AB}, {AC}]
    support, kept = majority_consensus(trees, strength=0.5)
    assert support[AB] == pytest.approx(2 / 3)
    assert support[AC] == pytest.approx(1 / 3)
    assert AB in kept
    assert AC not in kept


def test_majority_consensus_drops_incompatible_tie():
    # AB and BC each appear in half the trees and are incompatible (overlap on B,
    # neither nested): the greedy consensus must keep only one.
    trees = [{AB}, {AB}, {BC}, {BC}]
    _, kept = majority_consensus(trees, strength=0.5)
    assert len(kept) == 1
    assert kept[0] in (AB, BC)


def test_bootstrap_consensus_on_sample_corpus():
    res = bootstrap_consensus(corpus_dir=CORPUS, mfw_min=4, mfw_max=12, mfw_incr=4,
                              distance="delta")
    assert res.n_trees == 3
    assert res.mfw_values == [4, 8, 12]
    assert set(res.labels) == {
        "authorA_text1", "authorA_text2", "authorB_text1", "authorB_text2",
    }
    assert all(0.0 <= s <= 1.0 for s in res.support.values())
    # kept clades must be mutually compatible
    kept = res.consensus_clades
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            assert a <= b or b <= a or a.isdisjoint(b)


def test_bootstrap_consensus_needs_three_trees():
    with pytest.raises(ValueError):
        bootstrap_consensus(corpus_dir=CORPUS, mfw_min=10, mfw_max=10, mfw_incr=10)


def test_plot_bct_returns_figure():
    res = bootstrap_consensus(corpus_dir=CORPUS, mfw_min=4, mfw_max=12, mfw_incr=4,
                              distance="delta")
    assert isinstance(plot_bct(res), Figure)
