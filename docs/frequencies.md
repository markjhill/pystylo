# Frequencies

Building the documents × features frequency table, selecting the most-frequent-words
band, culling, and z-scoring.

!!! note "R stylo reference"
    `?make.frequency.list`, `?make.table.of.frequencies`, `?perform.culling`;
    MFW selection and z-scoring are documented inside `?stylo`.

## `frequency_table(corpus, *, relative=True)`

Build a documents × features table, columns ordered by overall corpus frequency (most
frequent first). With `relative=True` (stylo's default), cells are per-document
relative frequencies as percentages (`count / document length * 100`); otherwise raw
counts. Mirrors `make.table.of.frequencies`.

## `table_for_features(corpus, features, *, relative=True)`

Build a table using a given `features` list and order (features absent from a document
are 0) — how training and test sets are projected onto a shared feature list.

## `rank_features(corpus)`

Return features ranked by total raw frequency across the corpus, ties broken
alphabetically — stylo's `make.frequency.list` order.

!!! note "R stylo reference"
    `?make.frequency.list`

## `select_mfw(freq_table, mfw_min=100, mfw_max=100)`

Keep the `mfw_max` most frequent features (ranks 1..`mfw_max`), matching R stylo's
meaning of MFW. In stylo the `mfw.min`/`mfw.max` pair defines a *sweep* of top-N
feature-set sizes, so `mfw.min == mfw.max == N` selects the `N` most frequent
features — never a rank window. pystylo returns a single table, so selection takes
the top `mfw_max`; `mfw_min` is retained for sweep compatibility and imposes no lower
rank cut. This is consistent with `classify` and `bootstrap_consensus`.

## `cull(freq_table, culling_min=0, culling_max=100)`

Drop features present in fewer than `culling_min` percent (or more than `culling_max`
percent) of documents. `0` keeps everything; `100` keeps only features present in every
document. Mirrors `perform.culling`.

!!! note "R stylo reference"
    `?perform.culling`

## `zscores(freq_table, *, ddof=1)`

Standardise each feature column to mean 0, sd 1 — the preparation step for the Delta
family. Matches R `scale()` (sample sd, `ddof=1`). Used internally by the Delta
distances.
