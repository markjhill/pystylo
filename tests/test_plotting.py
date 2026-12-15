import os

import matplotlib

matplotlib.use("Agg")  # headless backend for tests

import pytest
from matplotlib.figure import Figure

import pystylo
from pystylo import plot_dendrogram, plot_mds, plot_pca

CORPUS = os.path.join(os.path.dirname(__file__), "parity", "corpus")


def _result():
    return pystylo.stylo(corpus_dir=CORPUS, mfw_min=1, mfw_max=12, distance="delta")


def test_dendrogram_returns_figure():
    assert isinstance(plot_dendrogram(_result().distance_table), Figure)


def test_pca_returns_figure():
    assert isinstance(plot_pca(_result().table_with_mfw), Figure)


def test_mds_returns_figure():
    assert isinstance(plot_mds(_result().distance_table), Figure)


def test_dendrogram_needs_two_samples():
    one = pystylo.stylo(texts={"only_1": "the cat sat on the mat the cat"}, mfw_min=1, mfw_max=3)
    with pytest.raises(ValueError):
        plot_dendrogram(one.distance_table)
