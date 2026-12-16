# Contrastive analysis (Zeta)

Finding the features one set of texts prefers or avoids relative to another — stylo's
`oppose()` and the Zeta family.

!!! note "R stylo reference"
    `?oppose`, `?zeta.craig`, `?zeta.eder`, `?zeta.chisquare`.

Following stylo, distinctiveness is measured on **segment presence**: each set is cut
into fixed-length slices, and a feature's score in a set is the percentage of that
set's slices in which it occurs (not its term frequency).

## `oppose(primary, secondary, ...)`

```python
pystylo.oppose(
    primary, secondary, *, method="craig",
    slice_length=3000, slice_overlap=0, rare_threshold=2, zeta_threshold=0.1,
    **tok,
) -> OpposeResult
```

Find features the `primary` set prefers or avoids relative to `secondary`. Each argument
is a `Corpus`, a `{name: tokens}` mapping, or a directory path (loaded with the `**tok`
tokeniser options). `method` is `"craig"`, `"eder"` or `"chisquare"` (the stylo
`oppose.method` names `"craig.zeta"` etc. are also accepted). Only features whose total
raw count across both sets exceeds `rare_threshold` are considered.

Returns an `OpposeResult` with `words_preferred`/`words_avoided` (feature → score
Series), `.preferred`/`.avoided` (name lists) and the `comparison` presence table.
Defaults match stylo's `stylo.default.settings` (`text.slice.length = 3000`,
`rare.occurrences.threshold = 2`, `zeta.filter.threshold = 0.1`, `oppose.method =
"craig.zeta"`).

```python
res = pystylo.oppose("Ferguson", "Hume", method="chisquare", slice_length=5000)
res.preferred[:10]   # features most distinctive of Ferguson
```

## Zeta measures

Each operates on a two-column comparison table (`primary`, `secondary` presence
percentages, indexed by feature) and returns `(preferred, avoided)` score Series.
All three are parity-verified against R stylo 0.7.71.

### `zeta_craig(comparison, threshold=0.1)`

Craig's Zeta: `(primary - secondary) / 100`; features beyond ±`threshold`. (`?zeta.craig`)

### `zeta_eder(comparison, threshold=0.1)`

Eder's Zeta: `(primary - secondary) / (primary + secondary)`, clipped to the open
interval (−1, 1), then thresholded. (`?zeta.eder`)

### `zeta_chisquare(comparison)`

Chi-square Zeta (stylo's home-brew variant): per feature, a 1-df goodness-of-fit
chi-square on the pair `(primary, secondary)`; features significant at p < 0.05 are
kept and scored by the statistic, descending. This is the "tuned" feature selection.
(`?zeta.chisquare`)
