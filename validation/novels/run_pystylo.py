"""Reproduce stylo's `novels` example with pystylo and check the Delta / Wurzburg
distance matrices against R stylo (see run_stylo.R), then build the consensus tree."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import pystylo

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(ROOT, "corpus")

# Relative-frequency table at 100 MFW (same as make.table.of.frequencies(head=100)).
table = pystylo.stylo(corpus_dir=CORPUS, mfw_min=1, mfw_max=100, distance=None).table_with_mfw

print("=== distance-matrix parity vs R stylo (100 MFW) ===")
for measure, csv in [("delta", "delta_mfw100.csv"), ("wurzburg", "wurzburg_mfw100.csv")]:
    dm = pystylo.distance_matrix(table, measure)
    ref = pd.read_csv(os.path.join(ROOT, csv), index_col=0)
    dm = dm.loc[ref.index, ref.columns]
    max_abs = float(np.max(np.abs(dm.to_numpy() - ref.to_numpy())))
    print(f"  {measure:9s} max |pystylo - stylo| = {max_abs:.2e}")

# Ward dendrogram on Wurzburg, to sit beside stylo_dendrogram.png.
dm_w = pystylo.distance_matrix(table, "wurzburg")
fig, ax = plt.subplots(figsize=(9, 5.5))
pystylo.plot_dendrogram(dm_w, method="ward", ax=ax)
ax.set_title("pystylo - Wurzburg (Cosine Delta), 100 MFW, Ward")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "pystylo_dendrogram.png"), dpi=130)

# Bootstrap consensus tree across 50/100/150 MFW.
bct = pystylo.bootstrap_consensus(
    corpus_dir=CORPUS, mfw_min=50, mfw_max=150, mfw_incr=50, distance="wurzburg"
)
fig, ax = plt.subplots(figsize=(9, 5.5))
pystylo.plot_bct(bct, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "pystylo_bct.png"), dpi=130)

print("\n=== consensus clades (fraction of trees supporting) ===")
for clade in sorted(bct.consensus_clades, key=len):
    print(f"  {bct.support[clade]:.2f}  {{{', '.join(sorted(clade))}}}")

# Did each author's novels group together?
authors = {}
for name in bct.labels:
    authors.setdefault(name.split("_")[0], set()).add(name)
clade_sets = [set(c) for c in bct.consensus_clades]
print("\nauthor groups recovered as a clade:")
for author, members in sorted(authors.items()):
    if len(members) > 1:
        print(f"  {author:8s} ({len(members)}): {'YES' if members in clade_sets else 'no'}")
