# Validation: pystylo vs R stylo

Each folder here reproduces a published-style stylometric analysis with **both** R
`stylo` (0.7.71) and **pystylo**, on the same bundled, public-domain texts, and compares
the results. Together they cover the three pillars of the package — unsupervised distance
analysis, supervised classification, and contrastive ("distinctive words") analysis — and
all run on stylo's default `English.all` tokenization.

| showcase | stylo feature | corpus | headline result |
|---|---|---|---|
| [`federalist/`](federalist/) | `classify()` — Delta, SVM, NSC | 85 Federalist Papers | Both attribute all 12 disputed papers to **Madison**; Delta distance table matches to ~5×10⁻¹⁵ (Delta 12/12, SVM 12/12, NSC 11/12) |
| [`novels/`](novels/) | `stylo()` — CA + bootstrap consensus tree | stylo's own 9-novel `novels` corpus | Delta & Würzburg distance matrices match to ~5×10⁻¹⁵; consensus tree recovers every author as a clade |
| [`shakespeare_marlowe/`](shakespeare_marlowe/) | `oppose()` — Craig's Zeta | 3 Shakespeare + 3 Marlowe plays | Identical preferred/avoided word sets (Jaccard 1.000) with Zeta scores matching to ~5×10⁻¹⁶ |

## How to run

Each folder has a `run_stylo.R`, a `run_pystylo.py`, and its own `README.md`. From a
folder:

```bash
Rscript run_stylo.R      # needs R with stylo installed
python run_pystylo.py    # needs pystylo installed; compares against the R output
```

`shakespeare_marlowe/` also has `fetch_corpus.py`, which downloads and cleans its plays
from Project Gutenberg (run it first); the other two bundle their texts directly.

## What "matches" means

The distance-based results (`federalist` Delta, `novels`) and the Zeta scores
(`shakespeare_marlowe`) agree with R stylo to machine precision (~10⁻¹⁵). Where pystylo
delegates to scikit-learn rather than reimplementing an R library — SVM (`e1071`/libsvm)
and NSC (`pamr`) — exact per-item agreement is not expected; pystylo targets behavioural
equivalence there, and any divergence is documented in that showcase's README. Likewise,
ordering *within* tied scores can differ without the result differing.

All bundled texts are public domain in the United States; Project Gutenberg boilerplate is
stripped, and the unmodified downloads (`_raw/`) are git-ignored.
