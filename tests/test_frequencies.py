import numpy as np

from pystylo.corpus import corpus_from_texts
from pystylo.frequencies import cull, frequency_table, select_mfw, zscores


def toy():
    return corpus_from_texts(
        {
            "d1": "the cat sat on the mat the cat",
            "d2": "the dog sat on the log the dog",
            "d3": "a bird flew over the house",
        }
    )


def test_relative_frequencies_are_percentages():
    # stylo expresses relative frequencies as percentages, so each document row
    # sums to 100.
    ft = frequency_table(toy())
    assert np.allclose(ft.sum(axis=1).values, 100.0)


def test_most_frequent_word_is_first_column():
    ft = frequency_table(toy())
    assert ft.columns[0] == "the"  # 7 occurrences, clearly most frequent


def test_select_mfw_keeps_top_n():
    ft = frequency_table(toy())
    top2 = select_mfw(ft, 1, 2)
    assert top2.shape[1] == 2
    assert list(top2.columns) == list(ft.columns[:2])


def test_select_mfw_is_top_n_not_a_rank_window():
    # R stylo's mfw=N means the N most frequent features. mfw_min is the start
    # of a sweep, never a lower rank cut: select_mfw(ft, N, N) must return the
    # top N, not the single rank-N feature. (Guards a degenerate 1-feature
    # distance table in stylo().)
    ft = frequency_table(toy())
    n = ft.shape[1]
    assert n >= 3
    band = select_mfw(ft, n, n)
    assert band.shape[1] == n
    assert list(band.columns) == list(ft.columns[:n])


def test_culling_keeps_only_ubiquitous_features():
    ft = frequency_table(toy())
    culled = cull(ft, culling_min=100)  # present in all three documents
    assert "the" in culled.columns
    assert bool((ft[culled.columns] > 0).all(axis=0).all())


def test_zscores_are_centred():
    z = zscores(select_mfw(frequency_table(toy()), 1, 5))
    assert np.allclose(z.mean(axis=0).values, 0.0, atol=1e-9)
