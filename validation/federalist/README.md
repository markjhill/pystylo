# Validation — The Federalist Papers

The canonical authorship-attribution benchmark (Mosteller & Wallace 1964): twelve
*Federalist* papers (Nos. 49–58, 62, 63) were claimed by both Alexander Hamilton and
James Madison; the established finding is that all twelve are **Madison's**. This case
checks that **pystylo reproduces R `stylo`'s attribution** on an identical corpus.

## Corpus

`corpus/` is built from the public-domain [Project Gutenberg edition](https://www.gutenberg.org/ebooks/18)
(eBook #18) by `../../` tooling — the Gutenberg boilerplate is stripped, so the files
are plain public-domain text. Papers are labelled from the byline printed under each
`No.` header; the disputed and joint sets follow the standard table.

| set | folder | papers |
|---|---|---|
| training (sole author) | `corpus/train/` | Hamilton 51, Madison 14, Jay 5 |
| disputed (test) | `corpus/test/` | 12: Nos. 49–58, 62, 63 |
| joint (excluded) | `corpus/joint/` | 3: Nos. 18–20 |

Regenerate from source with `python -I split_federalist.py pg18.txt corpus` (the
splitter lives alongside this README; the raw download is git-ignored).

## Method

Train on the sole-author papers (Hamilton / Madison / Jay), classify the 12 disputed
papers. Word unigrams, 300 MFW, no culling; three classifiers — Delta, SVM, NSC.
`run_stylo.R` and `run_pystylo.py` use identical settings and write
`stylo_predictions.csv` / `pystylo_predictions.csv`.

## Result

**Both tools attribute all 12 disputed papers to Madison** (majority across the three
classifiers) — the established result — and agree on the final attribution for
**12/12** papers.

Per individual classifier, pystylo matches R stylo on **33/36** predictions (91.7%):

| classifier | pystylo vs stylo agreement | note |
|---|:--:|---|
| Delta | 11/12 | differs only on No. 52, a borderline 1-NN near-tie |
| SVM | 11/12 | differs on No. 49; pystylo uses scikit-learn `SVC`, stylo `e1071` |
| NSC | 11/12 | differs on No. 62; pystylo uses scikit-learn, stylo `pamr` |

The non-Delta classifiers wrap scikit-learn, so exact per-paper agreement with stylo's
`e1071`/`pamr` is not expected on borderline papers — but the **conclusion is identical**:
every disputed paper is Madison's. See `stylo_predictions.csv` and
`pystylo_predictions.csv` for the full per-paper tables.
