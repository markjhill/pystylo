# pystylo

A Python port of the R package [**stylo**](https://cran.r-project.org/package=stylo)
(Eder, Rybicki, Kestemont & Pielström) for computational stylometry. pystylo is a
derivative work released under **GPL-3.0-or-later**; see the project `NOTICE` file for
attribution and citation.

The core frequency pipeline and the Delta distance family are numerically
parity-verified against **R stylo 0.7.71** (see `tests/parity/`). These docs mirror
stylo's function reference so that users who know the R package can find the Python
equivalent quickly.

## How names map

Parameter and function names follow stylo, with R's dots replaced by underscores:

| R stylo | pystylo |
|---|---|
| `stylo(mfw.min = 100)` | `pystylo.stylo(mfw_min=100)` |
| `classify(classification.method = "svm")` | `pystylo.classify(method="svm")` |
| `make.ngrams(tokens, 2)` | `pystylo.make_ngrams(tokens, 2)` |
| `delete.stop.words(...)` | `pystylo.delete_stop_words(...)` |

Every reference page carries a **"R stylo reference"** note pointing at the matching
help topic — open it in R with `?topic` (e.g. `?classify`), or find it in the
[CRAN reference manual](https://cran.r-project.org/web/packages/stylo/stylo.pdf).
The [Coverage vs R stylo](coverage.md) page maps all 53 documented stylo topics to
their pystylo status.

## Install

Not yet on PyPI. Install from source:

```bash
pip install git+https://github.com/markjhill/pystylo
# or, for a local clone with the notebook GUI:
pip install -e ".[gui]"
```

Runtime dependencies: numpy, pandas, scipy, scikit-learn. The GUI and plotting extras
add matplotlib and ipywidgets.

## Quickstart

```python
import pystylo

# Unsupervised: frequency table + distance matrix, then a cluster dendrogram.
res = pystylo.stylo(corpus_dir="corpus", mfw_min=1, mfw_max=100, distance="wurzburg")
pystylo.plot_dendrogram(res.distance_table)

# Supervised: classify held-out texts against a labelled training set.
out = pystylo.classify("primary_set", "secondary_set", mfw_max=200, method="svm")
print(out.accuracy, out.predicted)
```

Class labels are taken from the part of each sample's name before the first
underscore (`Hume_essay1.txt` → class `Hume`), exactly as stylo does.
