"""rolling_delta convenience (stylo's rolling.delta)."""
import pandas as pd

import pystylo


def test_rolling_delta_matches_rolling_classify_delta():
    training = {
        "austen_1": "she was very happy and kind and she smiled gently and was glad " * 5,
        "dickens_1": "the man walked the dark cold street and was grim and silent " * 5,
    }
    test = ("she was very happy and kind and she smiled gently and was glad "
            "the man walked the dark cold street and was grim and silent ") * 4

    kw = dict(slice_size=12, slice_overlap=0, mfw_max=10)
    a = pystylo.rolling_delta(training, test, **kw)
    b = pystylo.rolling_classify(training, test, method="delta", distance="delta", **kw)

    assert isinstance(a, pd.DataFrame)
    assert list(a.columns) == ["start_token", "predicted", "nearest_distance"]
    assert len(a) > 1
    pd.testing.assert_frame_equal(a, b)
