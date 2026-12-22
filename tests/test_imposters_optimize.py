"""imposters_optimize (stylo's imposters.optimize) threshold tuning."""
import pytest

import pystylo


def _reference():
    # two well-separated authors, three samples each
    return {
        "austen_1": "she was very happy and she was very kind and she smiled gently often",
        "austen_2": "she was very kind and she was very happy and she smiled gently often",
        "austen_3": "she was happy and kind and she smiled gently and she was very glad",
        "dickens_1": "the man walked the dark cold street and the man was grim and silent",
        "dickens_2": "the man walked the cold dark street and the man was silent and grim",
        "dickens_3": "the grim man walked the cold street and the man was dark and silent",
    }


def test_imposters_optimize_returns_valid_thresholds():
    opt = pystylo.imposters_optimize(
        _reference(), iterations=30, mfw_max=20, parameter_incr=0.1, random_state=0
    )
    assert isinstance(opt, pystylo.ImpostersOptimization)
    assert 0.0 <= opt.p1 <= opt.p2 <= 1.0
    assert 0.0 <= opt.c_at_1 <= 1.0
    # well-separated data should score well above chance
    assert opt.c_at_1 >= 0.5


def test_imposters_optimize_is_reproducible():
    kw = dict(iterations=30, mfw_max=20, parameter_incr=0.1, random_state=7)
    a = pystylo.imposters_optimize(_reference(), **kw)
    b = pystylo.imposters_optimize(_reference(), **kw)
    assert (a.p1, a.p2, a.c_at_1) == (b.p1, b.p2, b.c_at_1)


def test_imposters_optimize_needs_two_multi_sample_classes():
    with pytest.raises(ValueError):
        pystylo.imposters_optimize(
            {"a_1": "x y z", "a_2": "x y z", "b_1": "p q r"},  # only one class has >1
            iterations=5, mfw_max=5, parameter_incr=0.25,
        )
