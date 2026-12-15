import numpy as np
import pytest

from pystylo import DISTANCES, distance_matrix
from pystylo.corpus import corpus_from_texts
from pystylo.frequencies import frequency_table, select_mfw


def table():
    corpus = corpus_from_texts(
        {
            "a1": "the cat sat on the mat the cat ran fast today",
            "a2": "the cat sat on the mat the cat ran slow today",
            "b1": "a dog chased the ball in the park all the day",
        }
    )
    return select_mfw(frequency_table(corpus), 1, 6)


@pytest.mark.parametrize("name", sorted(set(DISTANCES)))
def test_distance_matrix_is_a_valid_metric_shape(name):
    d = distance_matrix(table(), name)
    m = d.values
    assert m.shape == (3, 3)
    assert np.allclose(np.diag(m), 0.0, atol=1e-9)  # zero self-distance
    assert np.allclose(m, m.T, atol=1e-9)           # symmetric
    assert (m >= -1e-9).all()                        # non-negative


def test_full_stylo_style_name_accepted():
    d = distance_matrix(table(), "dist.delta")
    assert d.shape == (3, 3)


def test_unknown_distance_raises():
    with pytest.raises(ValueError):
        distance_matrix(table(), "not.a.distance")
