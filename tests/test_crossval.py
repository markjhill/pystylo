import os

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import pystylo
from pystylo import cross_validate, plot_cv_accuracy
from pystylo.classification import classify
from pystylo.corpus import Corpus, load_corpus

CORPUS = os.path.join(os.path.dirname(__file__), "parity", "corpus")


def test_loo_shapes_and_band():
    cv = cross_validate(CORPUS, mfw_min=4, mfw_max=12, mfw_incr=4, distance="delta")
    assert cv.mfw_values == [4, 8, 12]
    assert list(cv.accuracy.index) == [4, 8, 12]
    assert cv.per_fold.shape == (4, 3)      # 4 held-out samples x 3 MFW
    assert cv.predictions.shape == (4, 3)
    assert 0.0 <= cv.best_accuracy <= 1.0
    assert cv.best_mfw in (4, 8, 12)


def test_loo_matches_manual_classify():
    """LOO must equal calling the parity-verified classify() per held-out sample."""
    mfw = 12
    cv = cross_validate(CORPUS, mfw_min=mfw, mfw_max=mfw, distance="delta")
    cp = load_corpus(CORPUS)
    names = cp.names

    correct = 0
    for h in names:
        tr = Corpus({n: cp.texts[n] for n in names if n != h})
        te = Corpus({h: cp.texts[h]})
        pred = classify(tr, te, mfw_min=mfw, mfw_max=mfw, distance="delta").predicted.iloc[0]
        assert cv.predictions.loc[h, mfw] == pred
        correct += pred == h.split("_", 1)[0]

    assert cv.accuracy.loc[mfw] == pytest.approx(correct / len(names))


def test_kfold_is_seeded_and_reproducible():
    a = cross_validate(CORPUS, mfw_min=6, mfw_max=6,
                       method="kfold", folds=2, random_state=0)
    b = cross_validate(CORPUS, mfw_min=6, mfw_max=6,
                       method="kfold", folds=2, random_state=0)
    pd.testing.assert_series_equal(a.accuracy, b.accuracy)
    assert a.predictions is None  # k-fold does not record per-sample predictions


def test_needs_three_samples():
    with pytest.raises(ValueError):
        cross_validate({"a_1": "the cat sat", "b_1": "the dog ran"},
                       mfw_min=2, mfw_max=2)


def test_singleton_class_is_skipped_not_fatal():
    cv = cross_validate(
        {
            "authorA_1": "the cat sat on the mat the cat ran away",
            "authorA_2": "the cat sat on the mat the cat jumped high",
            "authorB_1": "a dog barked and a dog ran very fast dog",
        },
        mfw_min=2, mfw_max=2, distance="delta",
    )
    # Holding out the only B sample leaves no B in training -> that fold is NaN.
    assert cv.per_fold.loc["authorB_1"].isna().all()
    assert np.isfinite(cv.best_accuracy)


def test_plot_cv_returns_figure():
    cv = cross_validate(CORPUS, mfw_min=4, mfw_max=12, mfw_incr=4, distance="delta")
    assert isinstance(plot_cv_accuracy(cv), Figure)
