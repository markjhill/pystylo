# Distances

Pairwise distance matrices over a frequency table. The Delta family z-scores the table
first (over the whole table, as stylo does); the others work on relative frequencies.

!!! note "R stylo reference"
    `?dist.delta` (and its aliases `dist.argamon`, `dist.eder`), `?dist.simple`,
    `?dist.wurzburg`, `?dist.cosine`, `?dist.minmax`, `?dist.entropy`.

## `distance_matrix(freqs, measure="delta")`

Compute a square distance matrix (a `DataFrame` indexed by document) for the named
`measure`. Parity-verified against stylo's `dist.*` functions.

## `distances_from_matrices(measure, raw, z)`

Lower-level: compute the matrix from a prepared relative-frequency matrix `raw` and its
z-scored form `z`. Used by the classifier, which controls scaling itself.

## Supported measures (`DISTANCES`)

| pystylo name | R stylo | z-scored | notes |
|---|---|---|---|
| `delta` | `dist.delta` | yes | Burrows's Delta (Manhattan on z-scores) |
| `argamon` | `dist.argamon` | yes | Argamon's linear (Euclidean on z-scores) |
| `eder` | `dist.eder` | yes | Eder's Delta (rank-weighted) |
| `eder.simple` | `dist.simple` | no | Eder's Simple Delta |
| `wurzburg` | `dist.wurzburg` | yes | Cosine Delta (Würzburg) |
| `cosine` | `dist.cosine` | no | cosine distance |
| `minmax` | `dist.minmax` | no | Min-Max (Ruzicka) |
| `canberra` | base R `dist()` | no | R's zero-column rescaling convention |
| `euclidean` | base R `dist()` | no | |
| `manhattan` | base R `dist()` | no | |

`canonical_measure(name)` resolves aliases; `uses_zscores(name)` reports whether a
measure operates on z-scores.

!!! warning "Not yet ported"
    `dist.entropy` (Entropy Distance) is not implemented. See
    [Coverage vs R stylo](coverage.md).
