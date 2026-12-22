# Analyses & plots

The top-level `stylo()` pipeline, bootstrap consensus trees, and the exploratory plots
(cluster analysis, PCA, MDS, cross-validation curve).

!!! note "R stylo reference"
    `?stylo` (the `analysis.type` options CA / MDS / PCA / BCT, `consensus.strength`,
    `linkage`), `?stylo.network` (consensus networks — see `network_edges` / `write_gexf`).

## `stylo(...)`

```python
pystylo.stylo(
    *, corpus=None, corpus_dir=None, texts=None,
    mfw_min=100, mfw_max=100, culling_min=0, culling_max=100,
    distance="delta", analyzed_features="w", ngram_size=1,
    lang="English.all", preserve_case=False, relative=True,
) -> StyloResult
```

Run the core pipeline: tokenise → relative-frequency table → culling → MFW band →
distance matrix. Provide exactly one corpus source. Set `distance=None` to skip the
distance step. Returns a `StyloResult` with `frequencies_full`, `table_with_mfw`,
`distance_table`, `features` and `params`. Mirrors `stylo()`'s data preparation.

## `bootstrap_consensus(...)`

```python
pystylo.bootstrap_consensus(
    corpus=None, *, corpus_dir=None, texts=None,
    mfw_min=100, mfw_max=300, mfw_incr=100,
    distance="delta", linkage_method="ward", consensus_strength=0.5,
    culling_min=0, culling_max=100,
    analyzed_features="w", ngram_size=1, lang="English.all", preserve_case=False,
) -> BCTResult
```

Compute a Bootstrap Consensus Tree: a dendrogram is built at each MFW setting
(`mfw_min`→`mfw_max` by `mfw_incr`, at least three), and the majority-rule consensus of
their clades is kept (support ≥ `consensus_strength`). Mirrors stylo's
`analysis.type = "BCT"`. The result carries `labels`, per-clade `support`, the kept
`consensus_clades`, `n_trees` and the nearest-neighbour `edges` tally used for the
network export below.

### Consensus network (`network_edges` / `network_nodes` / `write_gexf`)

```python
bct = pystylo.bootstrap_consensus(corpus_dir="corpus/", mfw_min=100, mfw_max=1000, mfw_incr=100)
pystylo.network_edges(bct)          # Source, Target, Weight (DataFrame)
pystylo.network_nodes(bct)          # Id, Label, Group
pystylo.write_gexf(bct, "net.gexf") # Gephi file
```

Export the consensus as a weighted network, mirroring stylo's `stylo.network` /
`network.tables`. Each edge weight is the number of MFW settings in which the two
samples were nearest neighbours; `Group` is the class label. `write_gexf` writes a
GEXF file for Gephi, and the edge/node tables are plain DataFrames (use `.to_csv()`
for Gephi's CSV import). This is a faithful reimplementation — the weights come from
pystylo's consensus, not stylo's networkD3 driver.

!!! note "R stylo reference"
    `?stylo` — `analysis.type = "BCT"`, `consensus.strength`, `mfw.incr`, `linkage`.

### `majority_consensus(clade_sets, strength=0.5)`

Majority-rule consensus of several trees given as sets of clades; returns
`(support, kept)`.

### `plot_bct(bct, *, ax=None)`

Draw a `BCTResult` as a rooted cladogram, labelling internal nodes with their
clade-support percentage. (stylo draws an unrooted consensus tree via `ape`.)

## Plots

!!! note "R stylo reference"
    `?stylo` — the `analysis.type` visualisations.

### `plot_dendrogram(distance_table, *, method="average", ax=None)`

Cluster-analysis dendrogram from a distance matrix (stylo's default CA; `method` is the
linkage, e.g. `"average"`/UPGMA, `"ward"`).

### `plot_pca(freq_table, *, standardize=True, ax=None)`

PCA scatter (PC1 vs PC2) of the MFW table, coloured and labelled by sample class.

### `plot_mds(distance_table, *, ax=None)`

Classical (Torgerson) MDS scatter from a precomputed distance matrix.

### `plot_cv_accuracy(cv_result, *, ax=None)`

Plot cross-validation accuracy against the MFW band (takes a `CVResult`), marking the
best setting.

## Sample-size diagnostics

```python
res = pystylo.sample_size_penalize(
    corpus_dir="corpus/", mfw=(100, 200, 500),
    sample_size_coverage=range(100, 5001, 100), iterations=100, random_state=0,
)
pystylo.plot_sample_size(res, target="Austen_Emma", variable="accuracy")
```

`sample_size_penalize` ports stylo's `samplesize.penalize`: for each tested text it
draws `iterations` random samples of each size in `sample_size_coverage` and
classifies them (Delta) against the other texts at each MFW setting, returning a
`SampleSizeResult` with per-text **accuracy** (fraction attributed to the true class)
and **diversity** (Simpson's index of the predicted classes) tables — rows = MFW,
columns = sample size. `plot_sample_size` draws one text's curves (one line per MFW),
after stylo's `plot.sample.size`. Being Monte-Carlo, this is behavioural (seed with
`random_state`); only the Delta classifier is supported.

!!! note "R stylo reference"
    `?samplesize.penalize`, `?plot.sample.size`.
