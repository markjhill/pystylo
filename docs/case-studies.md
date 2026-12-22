# Case studies: pystylo vs R stylo

These are end-to-end checks that pystylo reproduces R **stylo 0.7.71** on real
analyses, using the same bundled, public-domain texts and stylo's default
`English.all` tokenisation. Each runs *both* tools and compares the output. Together
they cover the three pillars of the package — unsupervised distance analysis,
supervised classification, and contrastive ("distinctive words") analysis — plus an
independent reproduction of a published study.

The runnable showcases (R script, Python script, data and full outputs) live under
[`validation/`](https://github.com/markjhill/pystylo/tree/main/validation) in the
repository.

## What "matches" means

The deterministic paths agree with R stylo to **machine precision (~10⁻¹⁵)**:
tokenisation, frequency tables, culling, the Delta family, and the Zeta/`oppose`
scores. Where pystylo delegates to scikit-learn instead of reimplementing an R
library — **SVM** (`e1071`/libsvm) and **NSC** (`pamr`) — exact per-item agreement is
not expected; pystylo targets *behavioural* equivalence there, and any divergence is
noted. Ordering *within* a block of tied scores can also differ without the result
differing. See [Parity with R stylo](coverage.md) for the per-component detail.

---

## 1. The Federalist Papers — `classify()`

The canonical authorship benchmark (Mosteller & Wallace 1964): twelve *Federalist*
papers (Nos. 49–58, 62, 63) were claimed by both Hamilton and Madison; the
established finding is that all twelve are **Madison's**.

**Method.** Train on the sole-author papers (Hamilton 51, Madison 14, Jay 5),
classify the 12 disputed papers. Word unigrams, 300 MFW, no culling; three
classifiers — Delta, SVM, NSC.

**Result.** Both tools attribute all 12 disputed papers to **Madison** (majority
across the three classifiers) and agree on the final attribution for **12/12**
papers. Per individual classifier, pystylo matches R stylo on **35/36** predictions:

| classifier | agreement | notes |
|---|:--:|---|
| Delta | **12/12** | classify distance table matches stylo to ~5×10⁻¹⁵ |
| SVM | **12/12** | scikit-learn `SVC` vs stylo's `e1071` (libsvm) |
| NSC | 11/12 (No. 62) | scikit-learn `NearestCentroid` vs stylo's `pamr` |

The Delta table matches to ~5×10⁻¹⁵: the two tools land on the same side for all 12
papers, including the borderline No. 52 (both call it Hamilton under Delta alone).
The lone NSC divergence on No. 62 is the expected consequence of `NearestCentroid`
vs `pamr` shrinkage and does not change the headline.

Identical per-paper predictions (head of each CSV):

<table>
<tr><th>stylo_predictions.csv</th><th>pystylo_predictions.csv</th></tr>
<tr><td>

| sample | method | predicted |
|---|---|---|
| disputed_49 | delta | Madison |
| disputed_50 | delta | Madison |
| disputed_51 | delta | Madison |
| disputed_52 | delta | Hamilton |
| disputed_53 | delta | Hamilton |

</td><td>

| sample | method | predicted |
|---|---|---|
| disputed_49 | delta | Madison |
| disputed_50 | delta | Madison |
| disputed_51 | delta | Madison |
| disputed_52 | delta | Hamilton |
| disputed_53 | delta | Hamilton |

</td></tr>
</table>

Full showcase and per-paper tables:
[`validation/federalist/`](https://github.com/markjhill/pystylo/tree/main/validation/federalist).

---

## 2. stylo's `novels` corpus — `stylo()`

The example corpus bundled *with* R stylo: nine public-domain 19th-century novels by
Jane Austen and the three Brontë sisters. Because this is the package authors' own
demonstration data, their published cluster result is the natural reference.

**Method.** Both tools load the identical corpus, build the 100-MFW
relative-frequency table, and compute distance matrices and a bootstrap consensus
tree.

**Distance matrices are identical to machine precision:**

| measure (100 MFW) | max \|pystylo − stylo\| |
|---|---|
| Delta | 4.9 × 10⁻¹⁵ |
| Würzburg (Cosine Delta) | 4.4 × 10⁻¹⁵ |

**Bootstrap consensus tree** (Würzburg, 50/100/150 MFW): every author's novels form a
clade with full support — the three Brontës group together and Austen sits apart,
matching stylo.

| author | novels | recovered as a clade? |
|---|:--:|:--:|
| Austen | 3 | ✅ (support 1.00) |
| C. Brontë | 3 | ✅ (support 1.00) |
| A. Brontë | 2 | ✅ (support 1.00) |

<table>
<tr><th>R stylo (Ward, Würzburg, 100 MFW)</th><th>pystylo (same)</th></tr>
<tr>
<td><img src="../assets/stylo_dendrogram.png" alt="stylo dendrogram" width="380"></td>
<td><img src="../assets/pystylo_dendrogram.png" alt="pystylo dendrogram" width="380"></td>
</tr>
</table>

pystylo's bootstrap consensus tree:

<img src="../assets/pystylo_bct.png" alt="pystylo bootstrap consensus tree" width="480">

Full showcase:
[`validation/novels/`](https://github.com/markjhill/pystylo/tree/main/validation/novels).

---

## 3. Shakespeare vs Marlowe — `oppose()` (Craig's Zeta)

The contrastive side of stylo — `oppose()` and the Zeta family — the way Craig &
Kinney used Zeta to separate a playwright's vocabulary from a contemporary's.

**Method.** Craig's Zeta via `oppose` with stylo's defaults: three Shakespeare plays
(Hamlet, Julius Caesar, Macbeth) vs three Marlowe plays (Doctor Faustus, Edward II,
Tamburlaine Pt 1), 3000-token slices, `English.all`. A feature's score in a set is
the percentage of that set's slices it occurs in; Craig's Zeta is
`(primary% − secondary%) / 100`.

**Result.** pystylo reproduces R stylo's Zeta **exactly** — the same word sets and the
same scores to machine precision:

| list | pystylo | stylo | shared (Jaccard) | max \|score diff\| |
|---|:--:|:--:|:--:|:--:|
| preferred (Shakespeare) | 1122 | 1122 | 1.000 | 5×10⁻¹⁶ |
| avoided (Marlowe) | 1474 | 1474 | 1.000 | 5×10⁻¹⁶ |

The only difference is ordering *within* the large block of tied ±1.0 scores (words
present in every slice of one set and none of the other), e.g. the top `preferred`
words — `vs`, `selfe`, `giue`, `vp`, `owne` — appear in both lists, all scoring 1.0,
in a different within-tie order. (These First-Folio original-spelling forms are a
property of the particular public-domain editions, not of the method.)

Full showcase:
[`validation/shakespeare_marlowe/`](https://github.com/markjhill/pystylo/tree/main/validation/shakespeare_marlowe).

---

## 4. *Who wrote* Sister Peg*?* — an independent published study

Beyond the bundled showcases, pystylo has been used to reproduce a **published
authorship study** end to end: Hill & Tolonen, "Who Wrote *Sister Peg*?"
(*Eighteenth-Century Studies* 54.4, 2021). The original analysis was pure R stylo; the
reproduction re-implements its full supervised grid, rolling analysis and
unsupervised trees on pystylo and compares against the paper and the authors' own
archived stylo output.

**Result — the reproduction confirms the paper on every primary figure.** All
**14/14** figure-level winners agree with the stylo archive:

| figure | pystylo | stylo archive | agrees |
|---|---|---|:--:|
| Fig 4 — by dataset | Ferguson wins all 10 | all 10 | ✅ |
| Fig 5 — untuned pooled | 2.0:1 Ferguson | 2.5:1 | ✅ |
| Fig 6 — chi²-tuned | 3.5:1 Ferguson | 4.4:1 | ✅ |
| Fig 9 — Bumbo chapters | Hume leads only at suspected-Bumbo | same | ✅ |
| Figs 7–8 — rolling | Ferguson throughout; Hume at ch III | — | ✅ |
| Fig 3 — consensus | Sister Peg → Ferguson (9/10 MFW) | edge weight 41 | ✅ |

Exact counts differ (sklearn vs `e1071` SVM internals), but every margin lands in the
same band, and the chi²-selected feature sets and frozen train/test splits were
verified line-for-line against the original R scripts. The reproduction also surfaced
a real bug in pystylo's `stylo()` MFW handling (a rank-band read of `mfw_min..mfw_max`
instead of top-N), which was fixed — see the note under
[`select_mfw`](frequencies.md). The supervised grid was never affected.

This is the strongest evidence of the three pillars working together: it is a real
study, not a constructed demo. The reproduction lives in its own project rather than
in pystylo's `validation/` (its corpus is not redistributed here).
