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


def test_select_mfw_band_is_1_based_inclusive():
    ft = frequency_table(toy())
    top2 = select_mfw(ft, 1, 2)
    assert top2.shape[1] == 2
    assert list(top2.columns) == list(ft.columns[:2])


def test_culling_keeps_only_ubiquitous_features():
    ft = frequency_table(toy())
    culled = cull(ft, culling_min=100)  # present in all three documents
    assert "the" in culled.columns
    assert bool((ft[culled.columns] > 0).all(axis=0).all())


def test_zscores_are_centred():
    z = zscores(select_mfw(frequency_table(toy()), 1, 5))
    assert np.allclose(z.mean(axis=0).values, 0.0, atol=1e-9)
