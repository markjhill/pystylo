# Bundled datasets

These example datasets are ported from the R package **stylo** (Eder, Rybicki,
Kestemont & Pielström), released under GPL-3.0-or-later. They are loaded via
`pystylo.load_galbraith()`, `pystylo.load_lee()` and `pystylo.load_novels()`.

| File | stylo object | What it is | Redistribution basis |
|------|--------------|------------|----------------------|
| `galbraith.csv.gz` | `galbraith` | 26 × 3000 relative-frequency table (Robert Galbraith / J. K. Rowling authorship case) | Derived data (frequencies only), from stylo under GPL-3 |
| `lee.csv.gz` | `lee` | 28 × 3000 relative-frequency table (Harper Lee case) | Derived data (frequencies only), from stylo under GPL-3 |
| `novels/*.txt.gz` | `novels` | 9 novels by Jane Austen and the Brontë sisters | Public domain (authors died well over a century ago) |

The frequency tables contain only numbers (most-frequent-word relative
frequencies), not the underlying copyrighted text; the novels are out of
copyright. No raw, in-copyright text is bundled.

Extracted from the installed stylo package's `data/*.rda` objects
(`write.csv` for the frequency tables; the tokenised novel texts joined and
gzipped). To regenerate, see `tests/parity/` and the extraction note in the
project history.
