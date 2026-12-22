"""sample_size_penalize / plot_sample_size (stylo's samplesize.penalize)."""
import numpy as np
import pytest

import pystylo


def _corpus():
    # two authors, two texts each, clearly separable and > 40 tokens each
    base_austen = ("she was very happy and she was very kind and she smiled gently "
                   "and she was glad and she was fond of her dear sister and mother ")
    base_dickens = ("the man walked the dark cold street and the man was grim and "
                    "silent and the man was poor and the city was vast and cruel ")
    return {
        "austen_1": base_austen * 2,
        "austen_2": (base_austen + "she often read her letters by the warm fire ") * 2,
        "dickens_1": base_dickens * 2,
        "dickens_2": (base_dickens + "the clerk toiled late within the grim office ") * 2,
    }


def _run():
    return pystylo.sample_size_penalize(
        texts=_corpus(), mfw=(5, 10), sample_size_coverage=[10, 20, 30],
        iterations=8, list_cutoff=20, random_state=0,
    )


def test_sample_size_penalize_shapes_and_ranges():
    res = _run()
    assert isinstance(res, pystylo.SampleSizeResult)
    assert set(res.test_texts) == {"austen_1", "austen_2", "dickens_1", "dickens_2"}
    for text in res.test_texts:
        acc = res.accuracy[text]
        div = res.diversity[text]
        assert list(acc.index) == ["mfw_5", "mfw_10"]
        assert list(acc.columns) == [10, 20, 30]
        assert acc.shape == div.shape == (2, 3)
        assert ((acc.values >= 0) & (acc.values <= 1)).all()
        assert ((div.values >= 0) & (div.values <= 1)).all()


def test_sample_size_penalize_reproducible():
    a = _run().accuracy["austen_1"]
    b = _run().accuracy["austen_1"]
    assert np.array_equal(a.values, b.values)


def test_sample_size_penalize_rejects_oversized_sample():
    with pytest.raises(ValueError):
        pystylo.sample_size_penalize(
            texts=_corpus(), mfw=(5,), sample_size_coverage=[100000],
            iterations=2, list_cutoff=10,
        )


def test_plot_sample_size_returns_figure():
    res = _run()
    fig = pystylo.plot_sample_size(res, target="austen_1", variable="accuracy")
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
