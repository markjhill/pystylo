"""Supervised classification, mirroring stylo's ``classify()``,
``rolling.classify()`` and ``imposters()``.

Faithful to stylo's Delta classification (verified against R stylo 0.7.71 in
tests/parity):

  * the feature list is ranked from the **training set only**
    (``reference.wordlist.of.all.samples = FALSE``);
  * relative frequencies are percentages of each document's length;
  * z-scoring (for the Delta family) uses the **training** mean and sd, applied
    to the test set (``z.scores.of.all.samples = FALSE``); the simple measures
    (euclidean/manhattan/canberra/cosine/eder.simple/minmax) run on raw relative
    frequencies;
  * each test document is assigned the class of its nearest training document
    (1-nearest-neighbour) under the chosen distance.

``rolling_classify`` and ``imposters`` are faithful ports of the algorithms but
are unit-tested rather than bit-for-bit parity-checked: rolling classification
depends on exact windowing, and the imposters method is stochastic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Union

import numpy as np
import pandas as pd

from .corpus import Corpus, corpus_from_texts, load_corpus, tokenize
from .distances import distances_from_matrices, uses_zscores
from .frequencies import cull, rank_features, table_for_features

CorpusArg = Union[Corpus, str, Mapping[str, str]]


def _coerce(obj: CorpusArg, tok: dict, what: str) -> Corpus:
    if isinstance(obj, Corpus):
        return obj
    if isinstance(obj, str):
        return load_corpus(obj, **tok)
    if isinstance(obj, Mapping):
        return corpus_from_texts(obj, **tok)
    raise TypeError(f"{what} must be a Corpus, a directory path, or a mapping of texts")


def _labels(names) -> List[str]:
    """Class label = the part of the sample name before the first underscore
    (stylo's ``gsub('_.*', '', name)``)."""
    return [str(n).split("_", 1)[0] for n in names]


@dataclass
class ClassificationResult:
    predicted: pd.Series
    expected: pd.Series
    accuracy: float
    ranking: List[List[str]]
    scores: List[List[float]]
    distance_table: pd.DataFrame
    confusion_matrix: pd.DataFrame
    features: List[str]
    params: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"ClassificationResult(n_test={len(self.predicted)}, "
            f"accuracy={self.accuracy:.3f}, distance={self.params.get('distance')!r})"
        )

    def performance(self, f_beta: float = 1.0) -> "PerformanceMeasures":
        """Per-class precision/recall/F and their macro averages, mirroring
        stylo's ``performance.measures`` (see :func:`performance_measures`)."""
        return performance_measures(self.predicted, self.expected, f_beta=f_beta)


@dataclass
class PerformanceMeasures:
    """Precision/recall/F per class plus macro averages and overall accuracy,
    mirroring stylo's ``performance.measures`` return value."""

    precision: pd.Series
    recall: pd.Series
    f: pd.Series
    accuracy: float
    avg_precision: float
    avg_recall: float
    avg_f: float


def performance_measures(predicted, expected, f_beta: float = 1.0) -> PerformanceMeasures:
    """Classification performance, faithful to stylo's ``performance.measures``.

    Over the sorted union of classes in ``predicted`` and ``expected``:
    precision = diag / column sums (per predicted class), recall = diag / row
    sums (per expected class), and ``F`` is the F-beta score (0 where
    precision + recall == 0). Averages are unweighted (macro) means over classes.
    ``predicted`` and ``expected`` are paired per sample; if both are Series they
    are aligned on ``predicted``'s index.
    """
    if isinstance(predicted, pd.Series) and isinstance(expected, pd.Series):
        expected = expected.reindex(predicted.index)
        pred = predicted.astype(str).tolist()
        exp = expected.astype(str).tolist()
    else:
        pred = [str(x) for x in predicted]
        exp = [str(x) for x in expected]
    if len(pred) != len(exp):
        raise ValueError("predicted and expected must have the same length")

    classes = sorted(set(pred) | set(exp))
    cm = pd.crosstab(pd.Series(exp), pd.Series(pred)).reindex(
        index=classes, columns=classes, fill_value=0
    )
    diag = np.diag(cm.values).astype(float)
    col = cm.values.sum(axis=0).astype(float)  # per predicted class
    row = cm.values.sum(axis=1).astype(float)  # per expected class
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(col == 0, 0.0, diag / col)
        recall = np.where(row == 0, 0.0, diag / row)
        denom = (f_beta ** 2) * precision + recall
        f = np.where(precision + recall == 0, 0.0,
                     (1 + f_beta ** 2) * precision * recall / denom)
    f = np.nan_to_num(f)
    accuracy = float(np.mean([p == e for p, e in zip(pred, exp)])) if pred else 0.0
    P = pd.Series(precision, index=classes)
    R = pd.Series(recall, index=classes)
    F = pd.Series(f, index=classes)
    return PerformanceMeasures(
        precision=P, recall=R, f=F, accuracy=accuracy,
        avg_precision=float(P.mean()), avg_recall=float(R.mean()), avg_f=float(F.mean()),
    )


@dataclass
class CVResult:
    """Cross-validation across an MFW band.

    ``accuracy`` is a Series indexed by MFW (mean accuracy over folds);
    ``per_fold`` is folds x MFW. For leave-one-out, ``predictions`` holds each
    sample's predicted class at each MFW.
    """

    mfw_values: List[int]
    accuracy: pd.Series
    per_fold: pd.DataFrame
    method: str
    labels: List[str]
    predictions: Optional[pd.DataFrame]
    params: dict = field(default_factory=dict)

    @property
    def best_mfw(self) -> int:
        return int(self.accuracy.idxmax())

    @property
    def best_accuracy(self) -> float:
        return float(self.accuracy.max())

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CVResult(method={self.method!r}, mfw={self.mfw_values[0]}..{self.mfw_values[-1]}, "
            f"best={self.best_mfw} MFW @ {self.best_accuracy:.3f})"
        )


#: Classifier methods pystylo supports (stylo's ``classification.method``).
CLASSIFIERS = ("delta", "knn", "svm", "naivebayes", "nsc")


def _feature_tables(tr, te, features, *, mfw_max, culling_min, culling_max):
    """Build the training/test relative-frequency tables for ``features``, cull
    the combined table if asked (stylo's ``culling.of.all.samples = TRUE``), and
    keep the top ``mfw_max`` columns."""
    tr_tab = table_for_features(tr, features)
    te_tab = table_for_features(te, features)
    if culling_min and culling_min > 0:
        kept = cull(pd.concat([tr_tab, te_tab]), culling_min, culling_max).columns
        tr_tab = tr_tab.loc[:, kept]
        te_tab = te_tab.loc[:, kept]
    n = min(mfw_max, tr_tab.shape[1])
    return tr_tab.iloc[:, :n], te_tab.iloc[:, :n]


def _ml_predict(tr_tab, te_tab, method, *, k_value, svm_kernel, svm_cost, nsc_shrink_threshold):
    """Predict test labels with a scikit-learn classifier, mirroring stylo's
    non-Delta methods. Feature preparation (MFW ranking, relative frequencies) is
    pystylo's; only the classifier head is scikit-learn, so these match stylo in
    behaviour but are not bit-for-bit identical.

      * ``knn``        -> Euclidean k-NN on relative frequencies (stylo: class::knn);
      * ``svm``        -> linear SVC with feature scaling (stylo: e1071 scale=TRUE);
      * ``naivebayes`` -> Gaussian NB (stylo: e1071::naiveBayes);
      * ``nsc``        -> nearest (shrunken) centroid (stylo: pamr).
    """
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    X_tr, X_te = tr_tab.values, te_tab.values
    y_tr = _labels(tr_tab.index)
    m = method.lower()
    if m == "knn":
        clf = KNeighborsClassifier(n_neighbors=min(k_value, len(y_tr)))
    elif m == "svm":
        clf = make_pipeline(StandardScaler(), SVC(kernel=svm_kernel, C=svm_cost))
    elif m in ("naivebayes", "nb"):
        clf = GaussianNB()
    elif m == "nsc":
        clf = NearestCentroid(shrink_threshold=nsc_shrink_threshold or None)
    else:
        raise ValueError(
            f"unknown method {method!r}; use one of {CLASSIFIERS}"
        )
    clf.fit(X_tr, y_tr)
    return list(clf.predict(X_te))


def _nn_classify(
    tr: Corpus,
    te: Corpus,
    features: List[str],
    *,
    mfw_max: int,
    distance: str,
    z_scores_both_sets: bool,
    culling_min: float,
    culling_max: float,
    no_of_candidates: int,
    method: str = "delta",
    k_value: int = 1,
    svm_kernel: str = "linear",
    svm_cost: float = 1.0,
    nsc_shrink_threshold: float = 0.0,
):
    """Train→test classification shared by classify / rolling / cross-validation.

    ``method="delta"`` is the parity-verified nearest-neighbour Delta classifier;
    the others (knn/svm/naivebayes/nsc) are scikit-learn-backed. Returns the same
    tuple shape for every method; for non-Delta methods the ranking, scores and
    distance table are empty."""
    tr_tab, te_tab = _feature_tables(
        tr, te, features, mfw_max=mfw_max, culling_min=culling_min, culling_max=culling_max
    )

    if method.lower() != "delta":
        preds = _ml_predict(
            tr_tab, te_tab, method, k_value=k_value, svm_kernel=svm_kernel,
            svm_cost=svm_cost, nsc_shrink_threshold=nsc_shrink_threshold,
        )
        empty = pd.DataFrame(index=list(te_tab.index))
        return preds, [], [], empty, list(te_tab.index), list(tr_tab.columns)

    # z-scores (training stats by default, else over both sets).
    if not z_scores_both_sets:
        mu = tr_tab.mean(axis=0)
        sd = tr_tab.std(axis=0, ddof=1).replace(0.0, 1.0)
    else:
        both = pd.concat([tr_tab, te_tab])
        mu = both.mean(axis=0)
        sd = both.std(axis=0, ddof=1).replace(0.0, 1.0)
    z_tr = (tr_tab - mu) / sd
    z_te = (te_tab - mu) / sd

    raw_combined = pd.concat([tr_tab, te_tab]).values
    z_combined = pd.concat([z_tr, z_te]).values
    full = distances_from_matrices(distance, raw_combined, z_combined)

    n_tr, n_te = tr_tab.shape[0], te_tab.shape[0]
    test_train = full[n_tr : n_tr + n_te, 0:n_tr]  # test rows x train cols

    train_labels = _labels(tr_tab.index)
    k = min(no_of_candidates, n_tr)
    preds, rankings, scores = [], [], []
    for h in range(n_te):
        order = np.argsort(test_train[h], kind="stable")[:k]
        preds.append(train_labels[order[0]])
        rankings.append([train_labels[i] for i in order])
        scores.append([float(test_train[h, i]) for i in order])

    dist_df = pd.DataFrame(test_train, index=list(te_tab.index), columns=list(tr_tab.index))
    return preds, rankings, scores, dist_df, list(te_tab.index), list(tr_tab.columns)


def classify(
    training: CorpusArg,
    test: CorpusArg,
    *,
    mfw_min: int = 100,
    mfw_max: int = 100,
    distance: str = "delta",
    method: str = "delta",
    k_value: int = 1,
    svm_kernel: str = "linear",
    svm_cost: float = 1.0,
    nsc_shrink_threshold: float = 0.0,
    culling_min: float = 0,
    culling_max: float = 100,
    z_scores_both_sets: bool = False,
    mfw_list_cutoff: int = 5000,
    no_of_candidates: int = 3,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> ClassificationResult:
    """Classify each test document against the training set.

    ``training`` and ``test`` may each be a :class:`Corpus`, a directory of
    ``.txt`` files, or a ``{name: raw_text}`` mapping. Class labels are taken
    from the part of each sample's name before the first underscore. Parameter
    names mirror stylo. ``mfw_max`` sets the size of the most-frequent-words band
    (the top features); a single setting is used (band iteration via an
    increment is not looped here).

    ``method`` is the classifier (stylo's ``classification.method``): ``"delta"``
    (default, the parity-verified nearest-neighbour Delta classifier, using
    ``distance``) or one of the scikit-learn-backed ``"knn"`` / ``"svm"`` /
    ``"naivebayes"`` / ``"nsc"``. For the non-Delta methods the returned ranking,
    scores and distance table are empty.
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    tr = _coerce(training, tok, "training")
    te = _coerce(test, tok, "test")

    features = rank_features(tr)[:mfw_list_cutoff]
    preds, rankings, scores, dist_df, test_index, used = _nn_classify(
        tr, te, features,
        mfw_max=mfw_max, distance=distance, method=method,
        k_value=k_value, svm_kernel=svm_kernel, svm_cost=svm_cost,
        nsc_shrink_threshold=nsc_shrink_threshold,
        z_scores_both_sets=z_scores_both_sets,
        culling_min=culling_min, culling_max=culling_max,
        no_of_candidates=no_of_candidates,
    )

    expected = _labels(test_index)
    predicted = pd.Series(preds, index=test_index, name="predicted")
    expected_s = pd.Series(expected, index=test_index, name="expected")
    correct = [p == e for p, e in zip(preds, expected)]
    accuracy = float(np.mean(correct)) if correct else float("nan")
    confusion = pd.crosstab(
        pd.Series(expected, name="expected"),
        pd.Series(preds, name="predicted"),
    )

    return ClassificationResult(
        predicted=predicted,
        expected=expected_s,
        accuracy=accuracy,
        ranking=rankings,
        scores=scores,
        distance_table=dist_df,
        confusion_matrix=confusion,
        features=used,
        params=dict(
            mfw_min=mfw_min, mfw_max=mfw_max, distance=distance, method=method,
            culling_min=culling_min, culling_max=culling_max,
            z_scores_both_sets=z_scores_both_sets,
        ),
    )


def rolling_classify(
    training: CorpusArg,
    test_text: Union[str, List[str]],
    *,
    slice_size: int = 5000,
    slice_overlap: int = 0,
    mfw_max: int = 100,
    distance: str = "delta",
    method: str = "delta",
    k_value: int = 1,
    svm_kernel: str = "linear",
    svm_cost: float = 1.0,
    nsc_shrink_threshold: float = 0.0,
    culling_min: float = 0,
    culling_max: float = 100,
    z_scores_both_sets: bool = False,
    mfw_list_cutoff: int = 5000,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> pd.DataFrame:
    """Slide a window over a single test text and classify each window against
    the training set (stylo's ``rolling.classify``).

    ``test_text`` is a raw string or a list of tokens. ``method`` selects the
    classifier (``"delta"`` default, or ``"knn"`` / ``"svm"`` / ``"naivebayes"``
    / ``"nsc"`` — the Sister Peg study used rolling SVM). Returns a DataFrame with
    one row per window: its start-token index, the predicted class, and (for the
    Delta method) the nearest-training distance.
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    tr = _coerce(training, tok, "training")
    toks = list(test_text) if isinstance(test_text, list) else tokenize(test_text, **tok)

    step = max(1, slice_size - slice_overlap)
    windows, starts = {}, []
    i = idx = 0
    while i + slice_size <= len(toks):
        windows[f"w{idx:04d}"] = toks[i : i + slice_size]
        starts.append(i)
        idx += 1
        i += step
    if not windows:
        raise ValueError(
            f"test text has {len(toks)} tokens, shorter than slice_size={slice_size}; "
            "no windows produced"
        )

    te = Corpus(windows)
    features = rank_features(tr)[:mfw_list_cutoff]
    preds, _, scores, _, test_index, _ = _nn_classify(
        tr, te, features,
        mfw_max=mfw_max, distance=distance, method=method,
        k_value=k_value, svm_kernel=svm_kernel, svm_cost=svm_cost,
        nsc_shrink_threshold=nsc_shrink_threshold,
        z_scores_both_sets=z_scores_both_sets,
        culling_min=culling_min, culling_max=culling_max,
        no_of_candidates=1,
    )
    if scores and len(scores) == len(preds):
        nearest = [s[0] for s in scores]
    else:  # non-Delta methods expose no nearest-neighbour distance
        nearest = [float("nan")] * len(preds)
    return pd.DataFrame(
        {"start_token": starts, "predicted": preds, "nearest_distance": nearest},
        index=test_index,
    )


def rolling_delta(
    training: CorpusArg,
    test_text: Union[str, List[str]],
    *,
    slice_size: int = 5000,
    slice_overlap: int = 0,
    mfw_max: int = 100,
    distance: str = "delta",
    culling_min: float = 0,
    culling_max: float = 100,
    mfw_list_cutoff: int = 5000,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> pd.DataFrame:
    """Rolling Delta: slide a window over ``test_text`` and attribute each window
    by nearest-neighbour Delta. A thin convenience over
    :func:`rolling_classify` with ``method="delta"`` (stylo's historical
    ``rolling.delta``); ``distance`` may be any Delta-family measure. Returns the
    same per-window DataFrame as :func:`rolling_classify`.
    """
    return rolling_classify(
        training, test_text,
        slice_size=slice_size, slice_overlap=slice_overlap, mfw_max=mfw_max,
        distance=distance, method="delta", culling_min=culling_min, culling_max=culling_max,
        mfw_list_cutoff=mfw_list_cutoff, analyzed_features=analyzed_features,
        ngram_size=ngram_size, lang=lang, preserve_case=preserve_case,
    )


def imposters(
    test: Union[str, List[str], Mapping[str, str]],
    reference: CorpusArg,
    *,
    distance: str = "wurzburg",
    iterations: int = 100,
    features_proportion: float = 0.5,
    mfw_max: int = 500,
    random_state: Optional[int] = None,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> pd.Series:
    """General Imposters (GI) verification, after Koppel & Winter / stylo's
    ``imposters``.

    For ``iterations`` rounds, a random ``features_proportion`` of the top
    ``mfw_max`` features is drawn; the test document's nearest neighbour among
    the reference set is found, and that document's class is tallied. The score
    for each class is the fraction of rounds it won — a value in [0, 1].

    The reference set (candidates plus imposters) is labelled by name prefix.
    This is a faithful port of the algorithm, but — being stochastic — it is not
    bit-for-bit identical to stylo; pass ``random_state`` for reproducibility.
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    ref = _coerce(reference, tok, "reference")
    if isinstance(test, (str, list)):
        test_corpus = Corpus({"test": list(test) if isinstance(test, list) else tokenize(test, **tok)})
    else:
        test_corpus = _coerce(test, tok, "test")

    features = rank_features(ref)[:mfw_max]
    ref_tab = table_for_features(ref, features)
    te_tab = table_for_features(test_corpus, features)

    # Standardise once, using the reference set's stats (for the Delta family).
    mu = ref_tab.mean(axis=0)
    sd = ref_tab.std(axis=0, ddof=1).replace(0.0, 1.0)
    z_ref = ((ref_tab - mu) / sd).values
    z_te = ((te_tab - mu) / sd).values
    raw_ref = ref_tab.values
    raw_te = te_tab.values

    ref_labels = _labels(ref_tab.index)
    classes = sorted(set(ref_labels))
    rng = np.random.default_rng(random_state)
    n_feat = ref_tab.shape[1]
    k = max(1, int(round(features_proportion * n_feat)))
    on_z = uses_zscores(distance)

    tallies = {c: 0 for c in classes}
    n_test = te_tab.shape[0]
    for _ in range(iterations):
        cols = rng.choice(n_feat, size=k, replace=False)
        if on_z:
            raw_sub = np.vstack([raw_ref[:, cols], raw_te[:, cols]])
            z_sub = np.vstack([z_ref[:, cols], z_te[:, cols]])
        else:
            raw_sub = np.vstack([raw_ref[:, cols], raw_te[:, cols]])
            z_sub = raw_sub  # unused for non-z measures
        full = distances_from_matrices(distance, raw_sub, z_sub)
        n_ref = raw_ref.shape[0]
        for t in range(n_test):
            row = full[n_ref + t, 0:n_ref]
            nearest = int(np.argmin(row))
            tallies[ref_labels[nearest]] += 1

    total = iterations * max(1, n_test)
    return pd.Series({c: tallies[c] / total for c in classes}, name="imposters_score")


@dataclass
class ImpostersOptimization:
    """Optimal GI score-shifting thresholds from :func:`imposters_optimize`.

    ``p1``/``p2`` are the lower/upper thresholds; ``c_at_1`` is the c@1 score
    achieved on the reference set at that pair.
    """

    p1: float
    p2: float
    c_at_1: float


def _rescale(score: float, p1: float, p2: float) -> float:
    """Kestemont et al. GI score shift (stylo's ``rescale``)."""
    if score < p1:
        return p1 * score
    if score <= p2:
        return 0.5
    return p2 + (1.0 - p2) * score


def _c_at_1(predicted, expected) -> float:
    """c@1 (Peñas & Rodríguez), stylo's ``c_at_1``: rewards abstentions (0.5)
    in proportion to accuracy on the answered cases."""
    N = len(predicted)
    if N == 0:
        return 0.0
    nc = nu = 0
    for p, e in zip(predicted, expected):
        if p == 0.5:
            nu += 1
        elif (p > 0.5) == (e > 0.5):
            nc += 1
    return (1.0 / N) * (nc + nu * nc / N)


def imposters_optimize(
    reference: CorpusArg,
    *,
    classes: Optional[List[str]] = None,
    parameter_incr: float = 0.01,
    distance: str = "wurzburg",
    iterations: int = 100,
    features_proportion: float = 0.5,
    mfw_max: int = 500,
    random_state: Optional[int] = None,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> ImpostersOptimization:
    """Tune the GI decision thresholds (``p1``, ``p2``), after stylo's
    ``imposters.optimize``.

    Over a leave-one-out pass of the labelled ``reference`` set (classes with only
    one sample are dropped), :func:`imposters` is run for each held-out document.
    The resulting scores are rescaled by candidate ``(p1, p2)`` thresholds on a
    ``parameter_incr`` grid, and the pair maximising c@1 is returned.

    Because :func:`imposters` is stochastic, this is a faithful port of the
    algorithm rather than bit-for-bit identical to stylo; pass ``random_state`` for
    reproducibility. The optimum is taken as the smallest ``(p1, p2)`` achieving the
    best c@1 (stylo's own index extraction is quirky; the scores are the same).
    """
    from collections import Counter

    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    ref = _coerce(reference, tok, "reference")
    names = list(ref.texts.keys())
    labels = classes if (classes and len(classes) == len(names)) else _labels(names)

    counts = Counter(labels)
    keep = [n for n, l in zip(names, labels) if counts[l] > 1]
    kept_labels = [l for n, l in zip(names, labels) if counts[l] > 1]
    if len(set(kept_labels)) < 2:
        raise ValueError("imposters_optimize needs >= 2 classes each with > 1 sample")
    classes_all = sorted(set(kept_labels))

    base = dict(
        distance=distance, iterations=iterations, features_proportion=features_proportion,
        mfw_max=mfw_max, random_state=random_state, analyzed_features=analyzed_features,
        ngram_size=ngram_size, lang=lang, preserve_case=preserve_case,
    )
    predicted_scores: List[float] = []
    expected_scores: List[float] = []
    for name, true in zip(keep, kept_labels):
        rest = _subset(ref, [n for n in keep if n != name])
        test_cp = _subset(ref, [name])
        series = imposters(test_cp, rest, **base).reindex(classes_all).fillna(0.0)
        predicted_scores.extend(float(series[c]) for c in classes_all)
        expected_scores.extend(1.0 if c == true else 0.0 for c in classes_all)

    steps = int(round(1.0 / parameter_incr))
    grid = [round(k * parameter_incr, 10) for k in range(steps + 1)]
    best = ImpostersOptimization(p1=0.0, p2=1.0, c_at_1=-1.0)
    for p1 in grid:
        for p2 in grid:
            if p2 < p1:
                continue
            pred = [_rescale(s, p1, p2) for s in predicted_scores]
            fit = _c_at_1(pred, expected_scores)
            if fit > best.c_at_1:
                best = ImpostersOptimization(p1=p1, p2=p2, c_at_1=fit)
    return best


# --- cross-validation across an MFW band ------------------------------------

def _subset(cp: Corpus, names) -> Corpus:
    return Corpus({n: cp.texts[n] for n in names})


def _mfw_curve(tr: Corpus, te: Corpus, features, mfw_values, nn_kwargs, train_classes):
    """Accuracy of one train/test split at each MFW setting. Only test documents
    whose class appears in the training set are counted (stylo's
    ``perfect.guessing``)."""
    accs, preds_by_mfw = {}, {}
    for m in mfw_values:
        preds, _, _, _, test_index, _ = _nn_classify(
            tr, te, features, mfw_max=m, no_of_candidates=1, **nn_kwargs
        )
        exp = _labels(test_index)
        judged = [p == e for p, e in zip(preds, exp) if e in train_classes]
        accs[m] = float(np.mean(judged)) if judged else float("nan")
        preds_by_mfw[m] = dict(zip(test_index, preds))
    return accs, preds_by_mfw


def _stratified_folds(names, classes, k, repeats, seed):
    """Stratified k-fold splits (optionally repeated), seeded. Each class's
    samples are shuffled and dealt round-robin into k folds."""
    from collections import defaultdict

    rng = np.random.default_rng(seed)
    by_class = defaultdict(list)
    for n, c in zip(names, classes):
        by_class[c].append(n)

    splits, labels = [], []
    for rep in range(repeats):
        buckets = [[] for _ in range(k)]
        for members in by_class.values():
            m = list(members)
            rng.shuffle(m)
            for i, nm in enumerate(m):
                buckets[i % k].append(nm)
        for f in range(k):
            test = buckets[f]
            if not test:
                continue
            tset = set(test)
            train = [n for n in names if n not in tset]
            if not train:
                continue
            splits.append((train, test))
            labels.append(f"rep{rep + 1}.fold{f + 1}" if repeats > 1 else f"fold{f + 1}")
    return splits, labels


def cross_validate(
    corpus: CorpusArg,
    *,
    mfw_min: int = 100,
    mfw_max: int = 100,
    mfw_incr: int = 100,
    method: str = "loo",
    folds: int = 5,
    repeats: int = 1,
    random_state: Optional[int] = None,
    distance: str = "delta",
    classifier: str = "delta",
    k_value: int = 1,
    svm_kernel: str = "linear",
    svm_cost: float = 1.0,
    nsc_shrink_threshold: float = 0.0,
    culling_min: float = 0,
    culling_max: float = 100,
    z_scores_both_sets: bool = False,
    mfw_list_cutoff: int = 5000,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> CVResult:
    """Estimate attribution accuracy across an MFW band by cross-validation.

    ``corpus`` is one labelled set (a :class:`Corpus`, a directory, or a
    ``{name: text}`` mapping); class labels are the part of each name before the
    first underscore. For every MFW setting from ``mfw_min`` to ``mfw_max``
    stepping by ``mfw_incr``, each fold trains a 1-NN classifier and classifies
    its held-out documents, with the feature list re-ranked and z-scored on that
    fold's training set (as stylo does).

    ``method="loo"`` (default) is leave-one-out; ``method="kfold"`` is stratified
    k-fold (``folds``), optionally ``repeats``-times with a fresh shuffle each
    time, seeded by ``random_state``.

    Note: stylo's own ``cv.folds`` uses repeated random resampling of the pooled
    corpus; pystylo offers the deterministic LOO (gold standard) and standard
    stratified k-fold instead. The underlying per-fold classifier is the
    parity-verified Delta classifier.
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    cp = _coerce(corpus, tok, "corpus")
    names = cp.names
    classes = _labels(names)
    if len(names) < 3:
        raise ValueError("cross-validation needs at least 3 samples")

    mfw_values = list(range(mfw_min, mfw_max + 1, max(1, mfw_incr)))
    nn_kwargs = dict(
        distance=distance, z_scores_both_sets=z_scores_both_sets,
        culling_min=culling_min, culling_max=culling_max,
        method=classifier, k_value=k_value, svm_kernel=svm_kernel,
        svm_cost=svm_cost, nsc_shrink_threshold=nsc_shrink_threshold,
    )

    if method == "loo":
        splits = [([n for n in names if n != h], [h]) for h in names]
        fold_labels = list(names)
    elif method == "kfold":
        if folds < 2:
            raise ValueError("kfold needs folds >= 2")
        splits, fold_labels = _stratified_folds(names, classes, folds, repeats, random_state)
    else:
        raise ValueError("method must be 'loo' or 'kfold'")

    rows, pred_records = [], {}
    for trn, ten in splits:
        tr = _subset(cp, trn)
        te = _subset(cp, ten)
        features = rank_features(tr)[:mfw_list_cutoff]
        accs, preds_by_mfw = _mfw_curve(tr, te, features, mfw_values, nn_kwargs, set(_labels(trn)))
        rows.append(accs)
        if method == "loo":
            for m, d in preds_by_mfw.items():
                for name, p in d.items():
                    pred_records.setdefault(name, {})[m] = p

    per_fold = pd.DataFrame(rows, index=fold_labels, columns=mfw_values)
    per_fold.columns.name = "mfw"
    accuracy = per_fold.mean(axis=0, skipna=True)
    accuracy.name = "accuracy"
    accuracy.index.name = "mfw"

    predictions = None
    if method == "loo":
        predictions = pd.DataFrame(
            {m: {name: pred_records[name].get(m) for name in names} for m in mfw_values}
        ).loc[list(names), mfw_values]
        predictions.index.name = "sample"
        predictions.columns.name = "mfw"

    return CVResult(
        mfw_values=mfw_values,
        accuracy=accuracy,
        per_fold=per_fold,
        method=method,
        labels=classes,
        predictions=predictions,
        params=dict(
            distance=distance,
            classifier=classifier,
            folds=folds if method == "kfold" else None,
            repeats=repeats if method == "kfold" else None,
            random_state=random_state,
            culling_min=culling_min, culling_max=culling_max,
            z_scores_both_sets=z_scores_both_sets,
        ),
    )
