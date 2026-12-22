"""Check that the tutorial corpus has LEARNABLE labels, not just a runnable pipeline.

Folds are grouped by AUTHOR (no author leakage), so a classifier must generalise a
category across authors. We report accuracy vs the majority-class baseline, and
sweep the MFW feature count to see whether weak axes are merely underpowered.
Authorship is leave-one-book-out over authors with >=2 works.
"""

from __future__ import annotations

import gzip
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import pystylo

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_FEATURES = 1000
# 100 MFW is almost all function words: we EXPECT genre to sit near baseline there
# (style, not topic) and to climb only as content-bearing words enter the feature set.
SWEEP = [100, 200, 500, 1000]

m = pd.read_csv(os.path.join(HERE, "metadata.csv"))
texts = {}
for _, r in m.iterrows():
    with gzip.open(os.path.join(HERE, "corpus", r.slug + ".txt.gz"), "rt", encoding="utf-8") as fh:
        texts[r.slug] = fh.read()

print("tokenising", len(texts), "texts ...", flush=True)
cp = pystylo.corpus_from_texts(texts)
feats = pystylo.rank_features(cp)[:MAX_FEATURES]
Xfull = pystylo.table_for_features(cp, feats).loc[m.slug].values
authors = m.author.values


def acc_at(mask, y, groups, nf):
    idx = np.where(mask)[0]
    Xs, ys, gs = Xfull[idx][:, :nf], np.asarray(y)[idx], np.asarray(groups)[idx]
    clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))
    pred = cross_val_predict(clf, Xs, ys, groups=gs, cv=LeaveOneGroupOut())
    return accuracy_score(ys, pred)


def row(mask, y, groups, label):
    idx = np.where(mask)[0]
    ys = np.asarray(y)[idx]
    base = pd.Series(ys).value_counts(normalize=True).max()
    accs = [acc_at(mask, y, groups, nf) for nf in SWEEP]
    cells = "  ".join(f"{nf}:{a:.2f}" for nf, a in zip(SWEEP, accs))
    best = max(accs)
    flag = "  <-- at/near baseline" if best <= base + 0.05 else ""
    print(f"{label:34} n={len(idx):3d} base={base:.2f}  {cells}{flag}")


allm = np.ones(len(m), dtype=bool)
real = (m.genre == "realist").values
print(f"\nMFW sweep {SWEEP}; author-grouped CV\n")
print("--- primary axes ---")
row(allm, m.genre, authors, "genre (5)")
row(allm, m.period, authors, "period (3)")
row(allm, m.gender, authors, "gender (all)")
row(allm, m.nat.replace({"CA": "US"}), authors, "nationality")
print("\n--- controlled: gender inside realist ---")
row(real, m.gender, authors, "gender|realist")
row(real & (m.period == "victorian").values, m.gender, authors, "gender|realist&victorian")
row(real & (m.period == "late").values, m.gender, authors, "gender|realist&late")
print("\n--- confound genres (gender should NOT be learnable) ---")
row((m.genre == "adventure").values, m.gender, authors, "gender|adventure")
row((m.genre == "historical").values, m.gender, authors, "gender|historical")

print("\n--- authorship (leave-one-book-out, >=2-work authors) ---")
rep = m.author.value_counts()
multi = m[m.author.isin(rep[rep >= 2].index)]
idx = multi.index.values
for nf in SWEEP:
    clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))
    pred = cross_val_predict(clf, Xfull[idx][:, :nf], multi.author.values,
                             groups=multi.slug.values, cv=LeaveOneGroupOut())
    print(f"  author  nf={nf:4d}  cls={multi.author.nunique()}  "
          f"chance={1/multi.author.nunique():.2f}  acc={accuracy_score(multi.author.values, pred):.2f}")
