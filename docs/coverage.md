# Coverage vs R stylo

How pystylo maps onto R **stylo 0.7.71**'s 53 documented help topics. Open any R topic
with `?topic` or in the
[CRAN reference manual](https://cran.r-project.org/web/packages/stylo/stylo.pdf).

**Legend:** ✅ ported &nbsp; 🟡 partial / behaves differently &nbsp; ⬜ not yet ported

| R stylo (`?topic`) | pystylo | Status | Notes |
|---|---|:--:|---|
| `assign.plot.colors` | (internal) | 🟡 | colouring by class is automatic in the plots |
| `change.encoding` | `change_encoding` | ✅ | re-encode a corpus folder |
| `check.encoding` | `check_encoding` | ✅ | guess encodings (via charset-normalizer) |
| `classify` | `classify` | ✅ | all five methods |
| `crossv` | `cross_validate` | 🟡 | LOO / stratified k-fold; stylo's scheme differs |
| `define.plot.area` | (internal) | 🟡 | handled by matplotlib |
| `delete.markup` | `delete_markup` | ✅ | strip HTML/XML/TEI before loading |
| `delete.stop.words` | `delete_stop_words` | ✅ | |
| `dist.cosine` | `distance_matrix("cosine")` | ✅ | |
| `dist.delta` (`dist.argamon`, `dist.eder`) | `distance_matrix("delta"/"argamon"/"eder")` | ✅ | |
| `dist.entropy` | `distance_matrix("entropy")` | ✅ | Entropy Distance |
| `dist.minmax` | `distance_matrix("minmax")` | ✅ | |
| `dist.simple` | `distance_matrix("eder.simple")` | ✅ | Eder's Simple Delta |
| `dist.wurzburg` | `distance_matrix("wurzburg")` | ✅ | Cosine Delta |
| `galbraith` | `load_galbraith` | ✅ | bundled frequency table |
| `gui.classify` | `gui` | 🟡 | one combined panel |
| `gui.oppose` | — | ⬜ | call `oppose` directly |
| `gui.stylo` | `gui` / `build_gui` | 🟡 | one combined panel |
| `imposters` | `imposters` | ✅ | |
| `imposters.optimize` | `imposters_optimize` | ✅ | tunes p1/p2 via c@1 (behavioural) |
| `lee` | `load_lee` | ✅ | bundled frequency table |
| `load.corpus` | `load_corpus` | ✅ | |
| `load.corpus.and.parse` | `load_corpus` | ✅ | load + tokenise in one step |
| `make.frequency.list` | `rank_features` | ✅ | |
| `make.ngrams` | `make_ngrams` | ✅ | |
| `make.samples` | `sample_corpus` | ✅ | |
| `make.table.of.frequencies` | `frequency_table` / `table_for_features` | ✅ | |
| `novels` | `load_novels` | ✅ | bundled public-domain texts |
| `oppose` | `oppose` | ✅ | word-selection stage |
| `parse.corpus` | `corpus_from_texts` / `load_corpus` | ✅ | |
| `parse.pos.tags` | — | ⬜ | POS-tag extraction |
| `perform.culling` | `cull` | ✅ | |
| `perform.delta` | `classify(method="delta")` | ✅ | |
| `perform.impostors` | `imposters` | 🟡 | obsolete in stylo; use `imposters` |
| `perform.knn` | `classify(method="knn")` | ✅ | scikit-learn `KNeighborsClassifier` |
| `perform.naivebayes` | `classify(method="naivebayes")` | ✅ | scikit-learn `GaussianNB` |
| `perform.nsc` | `classify(method="nsc")` | ✅ | scikit-learn `NearestCentroid` |
| `perform.svm` | `classify(method="svm")` | ✅ | scikit-learn `SVC` |
| `performance.measures` | `performance_measures` / `ClassificationResult.performance` | ✅ | precision/recall/F + macro averages |
| `plot.sample.size` | `plot_sample_size` | ✅ | accuracy/diversity vs sample size |
| `rolling.classify` | `rolling_classify` | ✅ | |
| `rolling.delta` | `rolling_delta` | ✅ | convenience over `rolling_classify` |
| `samplesize.penalize` | `sample_size_penalize` | ✅ | Monte-Carlo sample-size diagnostic (Delta) |
| `stylo` | `stylo` | ✅ | data pipeline + plots |
| `stylo.default.settings` | (keyword args) | 🟡 | no settings object; pass arguments |
| `stylo.network` | `bootstrap_consensus` + `network_edges` / `write_gexf` | ✅ | consensus network, GEXF/CSV export |
| `stylo.pronouns` | `stylo_pronouns` / `PRONOUNS` | ✅ | 8 languages ported |
| `txt.to.features` | `tokenize` / `make_ngrams` | ✅ | |
| `txt.to.words` | `tokenize` | ✅ | |
| `txt.to.words.ext` | `tokenize` | ✅ | `English.all` (default) / `English.contr` / `English` |
| `zeta.chisquare` | `zeta_chisquare` / `oppose("chisquare")` | ✅ | |
| `zeta.craig` | `zeta_craig` / `oppose("craig")` | ✅ | |
| `zeta.eder` | `zeta_eder` / `oppose("eder")` | ✅ | |

## Not yet ported

The one remaining analysis not ported is **`parse.pos.tags`** (POS-tag extraction),
deferred to avoid a heavy tagging dependency. The GUIs (`gui.stylo` / `gui.classify`
/ `gui.oppose`) are not reproduced panel-for-panel — pystylo has one combined `gui`
and you call `oppose` directly — but every underlying analysis is available as a
function. The non-Delta classifiers and the Imposters method wrap scikit-learn, so
they reproduce stylo's behaviour but not its exact numbers (R uses `class`, `e1071`
and `pamr`).
