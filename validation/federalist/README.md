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

Per individual classifier, pystylo now matches R stylo on **35/36** predictions (97.2%):

| classifier | agreement | notes |
|---|:--:|---|
| Delta | **12/12** | classify distance table matches stylo to ~5×10⁻¹⁵ |
| SVM | **12/12** | scikit-learn `SVC` vs stylo's `e1071` (libsvm) |
| NSC | 11/12 (No. 62) | scikit-learn `NearestCentroid` vs stylo's `pamr` — different library |

**Delta — exact.** This started as an 11/12 divergence on the borderline No. 52, which
traced to tokenisation: stylo's `classify` defaults to `corpus.lang = "English.all"`,
which keeps hyphenated compounds (`fellow-citizens`, `vice-president`,
`commander-in-chief`) and clitic contractions as single tokens, whereas pystylo's
tokeniser split them. That shifted the rank-300 MFW boundary and perturbed relative
frequencies by ~0.03 — enough to flip No. 52's tiny (~0.004) Hamilton/Madison margin.
pystylo's default tokeniser now matches stylo (`English.all`), and the classify Delta
distance table matches R stylo to **~5×10⁻¹⁵**, with all 12 disputed papers on the same
side as stylo. (The full-corpus `stylo()` pipeline likewise matches to ~1×10⁻¹⁵; see
`../novels/`.)

**NSC (No. 62) — expected.** pystylo delegates NSC to scikit-learn's `NearestCentroid`;
stylo uses R's `pamr`. Different shrinkage and tie-breaking mean exact per-paper agreement
is not expected and cannot be made identical without reimplementing `pamr`. pystylo
targets behavioural equivalence for the scikit-learn-backed classifiers, not bit-identity.
(SVM also delegates to scikit-learn, and here happens to agree 12/12.)

The headline is unaffected: both tools attribute all 12 disputed papers to Madison. See
`stylo_predictions.csv` and `pystylo_predictions.csv` for the full per-paper tables.
