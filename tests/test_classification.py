import numpy as np

from pystylo import classify, imposters, rolling_classify

# Two clearly separable "authors": one writes about the sea, one about code.
TRAIN = {
    "alice_1": "the sea and the wave and the tide the sea and the wave tide",
    "alice_2": "the wave and the sea the tide and the sea the wave and tide",
    "bob_1": "the code and the bug and the server the code and the bug server",
    "bob_2": "the bug and the code the server and the code the bug and server",
}
TEST = {
    "alice_3": "the sea and the tide and the wave the sea and the wave tide",
    "bob_3": "the code and the server and the bug the code and the bug server",
}


def test_classify_separates_two_authors():
    res = classify(TRAIN, TEST, mfw_min=1, mfw_max=8, distance="delta")
    assert res.predicted["alice_3"] == "alice"
    assert res.predicted["bob_3"] == "bob"
    assert res.accuracy == 1.0
    # distance table is test (2) x train (4)
    assert res.distance_table.shape == (2, 4)


def test_classify_confusion_matrix_shape():
    res = classify(TRAIN, TEST, mfw_min=1, mfw_max=8, distance="delta")
    assert set(res.confusion_matrix.index) <= {"alice", "bob"}
    assert int(res.confusion_matrix.values.sum()) == 2


def test_classify_accepts_other_distances():
    for measure in ("wurzburg", "cosine", "manhattan", "eder"):
        res = classify(TRAIN, TEST, mfw_min=1, mfw_max=8, distance=measure)
        assert res.accuracy == 1.0


def test_rolling_classify_tracks_a_style_switch():
    train = {"alice_1": TRAIN["alice_1"], "bob_1": TRAIN["bob_1"]}
    text = ("the sea and the wave and the tide " * 5) + ("the code and the bug and the server " * 5)
    df = rolling_classify(train, text, slice_size=20, slice_overlap=0, mfw_max=6, distance="delta")
    assert len(df) >= 2
    assert set(df["predicted"]) <= {"alice", "bob"}
    assert df["predicted"].iloc[0] == "alice"
    assert df["predicted"].iloc[-1] == "bob"


def test_rolling_classify_errors_when_text_too_short():
    import pytest

    with pytest.raises(ValueError):
        rolling_classify({"alice_1": TRAIN["alice_1"]}, "too short", slice_size=5000)


REFERENCE = {
    "alice_1": TRAIN["alice_1"],
    "alice_2": TRAIN["alice_2"],
    "bob_1": TRAIN["bob_1"],
    "bob_2": TRAIN["bob_2"],
    "carol_1": "the sky and the cloud and the rain the sky and the cloud rain",
    "carol_2": "the cloud and the sky the rain and the sky the cloud and rain",
}


def test_imposters_identifies_the_author():
    scores = imposters(
        TEST["alice_3"], REFERENCE,
        mfw_max=12, iterations=60, random_state=0, distance="wurzburg",
    )
    assert scores.idxmax() == "alice"
    assert (scores >= 0).all() and (scores <= 1).all()


def test_imposters_is_deterministic_with_a_seed():
    kw = dict(mfw_max=12, iterations=40, random_state=7, distance="wurzburg")
    a = imposters(TEST["bob_3"], REFERENCE, **kw)
    b = imposters(TEST["bob_3"], REFERENCE, **kw)
    assert (a == b).all()
