# Bundled datasets

pystylo ships the same three example datasets as R stylo, so the tutorials and
case studies run with no downloads.

```python
import pystylo

galbraith = pystylo.load_galbraith()   # DataFrame, 26 x 3000
lee       = pystylo.load_lee()         # DataFrame, 28 x 3000
novels    = pystylo.load_novels()      # {name: raw_text}, 9 novels
corpus    = pystylo.load_novels(as_corpus=True)   # tokenised Corpus
```

| Loader | stylo object | Returns | What it is |
|--------|--------------|---------|------------|
| `load_galbraith()` | `galbraith` | `DataFrame` (26 × 3000) | relative-frequency table, "Cuckoo's Calling" (Robert Galbraith / J. K. Rowling) case |
| `load_lee()` | `lee` | `DataFrame` (28 × 3000) | relative-frequency table, Harper Lee case |
| `load_novels()` | `novels` | `dict[str, str]` or `Corpus` | nine novels by Jane Austen and the Brontë sisters |

The frequency tables (`galbraith`, `lee`) are indexed by document (`author_title`),
with one column per most-frequent word — ready to pass to `distance_matrix`,
`classify` (as a feature table) or `cull`. `load_novels` returns raw texts suitable
for `stylo`, `bootstrap_consensus` or `corpus_from_texts`.

!!! note "Provenance & licensing"
    Ported from the R package **stylo** (GPL-3). The frequency tables hold only
    derived numbers (not the underlying copyrighted text); the novels are out of
    copyright. No raw, in-copyright text is bundled. See
    `src/pystylo/data/README.md`.

!!! note "R stylo reference"
    `?galbraith`, `?lee`, `?novels`.
