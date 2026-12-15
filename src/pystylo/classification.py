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
):
    """Core training→test 1-NN classification shared by classify / rolling."""
    tr_tab = table_for_features(tr, features)
    te_tab = table_for_features(te, features)

    # Culling (stylo default culling.of.all.samples = TRUE: cull the combined
    # table, then split). Default culling of 0 keeps everything.
    if culling_min and culling_min > 0:
        kept = cull(pd.concat([tr_tab, te_tab]), culling_min, culling_max).columns
        tr_tab = tr_tab.loc[:, kept]
        te_tab = te_tab.loc[:, kept]

    # Most-frequent-words band: the top `mfw_max` features.
    n = min(mfw_max, tr_tab.shape[1])
    tr_tab = tr_tab.iloc[:, :n]
    te_tab = te_tab.iloc[:, :n]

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
    culling_min: float = 0,
    culling_max: float = 100,
    z_scores_both_sets: bool = False,
    mfw_list_cutoff: int = 5000,
    no_of_candidates: int = 3,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English",
    preserve_case: bool = False,
) -> ClassificationResult:
    """Classify each test document by its nearest training document.

    ``training`` and ``test`` may each be a :class:`Corpus`, a directory of
    ``.txt`` files, or a ``{name: raw_text}`` mapping. Class labels are taken
    from the part of each sample's name before the first underscore. Parameter
    names mirror stylo. ``mfw_max`` sets the size of the most-frequent-words band
    (the top features); a single setting is used (band iteration via an
    increment is not looped here).
    """
    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    tr = _coerce(training, tok, "training")
    te = _coerce(test, tok, "test")

    features = rank_features(tr)[:mfw_list_cutoff]
    preds, rankings, scores, dist_df, test_index, used = _nn_classify(
        tr, te, features,
        mfw_max=mfw_max, distance=distance,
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
            mfw_min=mfw_min, mfw_max=mfw_max, distance=distance,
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
    culling_min: float = 0,
    culling_max: float = 100,
    z_scores_both_sets: bool = False,
    mfw_list_cutoff: int = 5000,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English",
    preserve_case: bool = False,
) -> pd.DataFrame:
    """Slide a window over a single test text and classify each window against
    the training set (stylo's ``rolling.classify``).

    ``test_text`` is a raw string or a list of tokens. Returns a DataFrame with
    one row per window: its start-token index and the predicted class.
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
        mfw_max=mfw_max, distance=distance,
        z_scores_both_sets=z_scores_both_sets,
        culling_min=culling_min, culling_max=culling_max,
        no_of_candidates=1,
    )
    return pd.DataFrame(
        {
            "start_token": starts,
            "predicted": preds,
            "nearest_distance": [s[0] for s in scores],
        },
        index=test_index,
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
    lang: str = "English",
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
