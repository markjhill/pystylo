# Classification

Supervised attribution (`classify`), cross-validation across an MFW band
(`cross_validate`), sequential/rolling classification (`rolling_classify`) and
authorship verification (`imposters`).

!!! note "R stylo reference"
    `?classify`, `?perform.delta`, `?perform.knn`, `?perform.svm`,
    `?perform.naivebayes`, `?perform.nsc`, `?crossv`, `?performance.measures`,
    `?rolling.classify`, `?imposters`.

## `classify(training, test, ...)`

```python
pystylo.classify(
    training, test, *,
    mfw_min=100, mfw_max=100, distance="delta", method="delta",
    k_value=1, svm_kernel="linear", svm_cost=1.0, nsc_shrink_threshold=0.0,
    culling_min=0, culling_max=100, z_scores_both_sets=False,
    mfw_list_cutoff=5000, no_of_candidates=3,
    analyzed_features="w", ngram_size=1, lang="English.all", preserve_case=False,
) -> ClassificationResult
```

Classify each test document against the training set. `training`/`test` may each be a
`Corpus`, a directory of `.txt` files, or a `{name: raw_text}` mapping. `method` is one
of `delta`, `knn`, `svm`, `naivebayes`, `nsc` (the non-Delta methods wrap scikit-learn,
so they match stylo in behaviour but not bit-for-bit — stylo uses `class`, `e1071` and
`pamr`). Class labels come from each sample's name before the first underscore.

Returns a `ClassificationResult` with `predicted`, `expected`, `accuracy`,
`confusion_matrix`, and (for Delta) the `distance_table`, `ranking` and `scores`.

### Performance measures

```python
pm = result.performance(f_beta=1.0)           # or
pm = pystylo.performance_measures(predicted, expected, f_beta=1.0)
```

`performance_measures` (and the `ClassificationResult.performance` shortcut) ports
stylo's `performance.measures`: per-class `precision` (diag / column sums), `recall`
(diag / row sums) and F-beta `f` over the sorted union of classes, plus `accuracy` and
the unweighted macro averages `avg_precision` / `avg_recall` / `avg_f`. Parity-verified
against R stylo.

!!! note "R stylo reference"
    `?classify` and the `perform.*` method pages. The feature-prep defaults mirror
    stylo: ranking from the training set only, culling applied, no cross-set z-scoring.

## `cross_validate(corpus, ...)`

```python
pystylo.cross_validate(
    corpus, *, mfw_min=100, mfw_max=100, mfw_incr=100,
    method="loo", folds=5, repeats=1, random_state=None,
    distance="delta", classifier="delta",
    k_value=1, svm_kernel="linear", svm_cost=1.0, nsc_shrink_threshold=0.0,
    culling_min=0, culling_max=100, ...,
) -> CVResult
```

Cross-validate a single labelled corpus across an MFW band (`method="loo"` for
leave-one-out, or stratified k-fold). `classifier` selects the method as in `classify`.
Returns a `CVResult` (`accuracy` Series indexed by MFW, `per_fold` table,
`best_mfw`/`best_accuracy`). Plot it with `plot_cv_accuracy`.

!!! note "R stylo reference"
    `?crossv` (stylo's cross-validation; pystylo's LOO / k-fold scheme differs in
    detail) and `?performance.measures`.

## `rolling_classify(training, test_text, ...)`

```python
pystylo.rolling_classify(
    training, test_text, *, slice_size=5000, slice_overlap=0,
    mfw_max=100, distance="delta", method="delta", ...,
) -> pandas.DataFrame
```

Slide a window (`slice_size`, step `slice_size - slice_overlap`) over a single test text
and classify each window against the training set — stylo's `rolling.classify`. Returns
a per-window table of predictions (and, for Delta, nearest-class distances).

### `rolling_delta(training, test_text, ...)`

A thin convenience over `rolling_classify` with `method="delta"`, for the older
Delta-only rolling analysis (stylo's `rolling.delta`). Returns the same per-window
DataFrame; `distance` may be any Delta-family measure.

!!! note "R stylo reference"
    `?rolling.classify`, `?rolling.delta`.

## `imposters(test, reference, ...)`

```python
pystylo.imposters(
    test, reference, *, distance="wurzburg", iterations=100,
    features_proportion=0.5, mfw_max=500, random_state=None, ...,
) -> pandas.Series
```

General Imposters (GI) verification after Koppel & Winter / stylo's `imposters`. Over
`iterations` rounds a random `features_proportion` of the top `mfw_max` features is
drawn; the test document's nearest reference neighbour is tallied by class, and the
score is the proportion of rounds each class wins.

### `imposters_optimize(reference, ...)`

```python
opt = pystylo.imposters_optimize(reference, *, parameter_incr=0.01, random_state=None, ...)
# -> ImpostersOptimization(p1, p2, c_at_1)
```

Tune the GI decision thresholds `(p1, p2)`, after stylo's `imposters.optimize`. A
leave-one-out pass over the labelled `reference` set (classes with a single sample
are dropped) runs `imposters` for each held-out document; the scores are rescaled by
candidate `(p1, p2)` pairs on a `parameter_incr` grid (the Kestemont et al. score
shift) and the pair maximising **c@1** is returned. Like `imposters` this is
stochastic — pass `random_state` for reproducibility.

!!! note "R stylo reference"
    `?imposters` (and the obsolete `?perform.impostors`), `?imposters.optimize`.
