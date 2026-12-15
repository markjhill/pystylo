"""Features the Sister Peg study needs beyond Delta: the knn/svm/naivebayes/nsc
classifiers (in classify / cross_validate / rolling_classify) and text sampling."""

import os

import pytest

from pystylo import classify, cross_validate, rolling_classify, sample_corpus
from pystylo.classification import CLASSIFIERS, _labels
from pystylo.corpus import Corpus, load_corpus

CORPUS = os.path.join(os.path.dirname(__file__), "parity", "corpus")

VALID = {"authorA", "authorB"}


def _split():
    cp = load_corpus(CORPUS)
    tr = Corpus({n: cp.texts[n] for n in cp.names if n.endswith("text1")})
    te = Corpus({n: cp.texts[n] for n in cp.names if n.endswith("text2")})
    return tr, te


# NSC divides by zero with 1 training sample per class (this toy split); harmless.
@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
@pytest.mark.parametrize("method", ["knn", "svm", "naivebayes", "nsc"])
def test_classifier_methods_produce_valid_predictions(method):
    tr, te = _split()
    res = classify(tr, te, mfw_min=12, mfw_max=12, method=method)
    assert len(res.predicted) == 2
    assert set(res.predicted) <= VALID
    assert 0.0 <= res.accuracy <= 1.0


def test_delta_is_still_the_default():
    tr, te = _split()
    assert classify(tr, te, mfw_min=12, mfw_max=12).params["method"] == "delta"


def test_classifiers_constant_is_complete():
    assert CLASSIFIERS == ("delta", "knn", "svm", "naivebayes", "nsc")


def test_unknown_method_raises():
    tr, te = _split()
    with pytest.raises(ValueError):
        classify(tr, te, mfw_min=12, mfw_max=12, method="bogus")


def test_cross_validate_accepts_a_classifier():
    cv = cross_validate(CORPUS, mfw_min=4, mfw_max=12, mfw_incr=4,
                        classifier="svm", method="loo")
    assert cv.params["classifier"] == "svm"
    assert 0.0 <= cv.best_accuracy <= 1.0


def test_rolling_classify_with_svm():
    tr, _ = _split()
    test_text = "the cat sat on the mat and then the dog ran across the field " * 12
    out = rolling_classify(tr, test_text, method="svm", slice_size=20, mfw_max=12)
    assert len(out) > 0
    assert set(out["predicted"]) <= VALID
    assert out["nearest_distance"].isna().all()  # SVM exposes no NN distance


# --- sampling ---------------------------------------------------------------

def test_sample_corpus_normal_blocks_and_labels():
    cp = Corpus({"authorA_text1": ["w"] * 25, "authorB_text1": ["x"] * 8})
    s = sample_corpus(cp, 10, sampling="normal")
    # 25 tokens -> two 10-token blocks (remainder dropped); 8 tokens -> none.
    assert set(s.names) == {"authorA_text1_1", "authorA_text1_2"}
    assert all(len(t) == 10 for t in s.texts.values())
    assert _labels(s.names) == ["authorA", "authorA"]


def test_sample_corpus_overlap():
    cp = Corpus({"a_1": [str(i) for i in range(30)]})
    s = sample_corpus(cp, 10, overlap=5)  # step 5 -> starts 0,5,10,15,20
    assert len(s.names) == 5


def test_sample_corpus_too_short_raises():
    with pytest.raises(ValueError):
        sample_corpus(Corpus({"a_1": ["w"] * 3}), 10)


def test_sample_corpus_random_is_seeded():
    cp = Corpus({"a_1": [str(i) for i in range(100)]})
    r1 = sample_corpus(cp, 10, sampling="random", number_of_samples=3, random_state=1)
    r2 = sample_corpus(cp, 10, sampling="random", number_of_samples=3, random_state=1)
    assert r1.names == r2.names
    assert r1.texts == r2.texts
