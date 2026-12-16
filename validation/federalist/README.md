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

Per individual classifier, pystylo matches R stylo on **33/36** predictions (91.7%).
The causes differ by classifier and are worth stating plainly:

| classifier | agreement | difference | status |
|---|:--:|---|---|
| Delta | 11/12 (No. 52) | classify distance tables differ by up to ~0.03 | **correctable — pystylo discrepancy** |
| SVM | 11/12 (No. 49) | different library (libsvm vs scikit-learn) | expected; not bit-identical |
| NSC | 11/12 (No. 62) | different library (pamr vs scikit-learn) | expected; not bit-identical |

**Delta (No. 52) — a real, correctable discrepancy, not a coincidence.** The
full-corpus `stylo()` pipeline matches R stylo to ~1×10⁻¹⁵ (see `../novels/`), so the
Delta *maths* is correct. But in the *supervised* pipeline the two tools' classify
distance tables differ by up to ~0.03. The cause is the z-scoring reference scope:
stylo's `classify` default `z.scores.of.all.samples = FALSE` standardises features using
the **training set's** means/SDs, whereas pystylo standardises over the **combined**
train+test table. On No. 52 the Hamilton/Madison margin is tiny (~0.004 in stylo), so the
small shift flips it; the other 11 papers have wider margins and are unaffected. This is
tracked as a fix to align pystylo's classify z-scoring scope with stylo.

**SVM (No. 49) / NSC (No. 62) — expected.** pystylo delegates these to scikit-learn
(`SVC`, `NearestCentroid`); stylo uses R's `e1071` (libsvm) and `pamr`. Different
solvers, scaling conventions, shrinkage and tie-breaking mean exact per-paper agreement
is not expected and cannot be made identical without reimplementing those libraries.
pystylo targets behavioural equivalence here, not bit-identity.

The headline is unaffected: both tools attribute all 12 disputed papers to Madison. See
`stylo_predictions.csv` and `pystylo_predictions.csv` for the full per-paper tables.
