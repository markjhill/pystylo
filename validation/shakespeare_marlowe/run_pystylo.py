#!/usr/bin/env python3
"""Reproduce stylo's oppose() (Craig's Zeta, Shakespeare vs Marlowe) with pystylo
and compare the preferred/avoided word lists and scores against R stylo
(see run_stylo.R). Run run_stylo.R first to produce the stylo_*.csv fixtures."""
import os
import numpy as np
import pandas as pd
import pystylo

HERE = os.path.dirname(os.path.abspath(__file__))
PRIMARY = os.path.join(HERE, "corpus", "shakespeare")
SECONDARY = os.path.join(HERE, "corpus", "marlowe")

res = pystylo.oppose(PRIMARY, SECONDARY, method="craig",
                     slice_length=3000, slice_overlap=0)
res.words_preferred.rename_axis("word").reset_index(name="score").to_csv(
    os.path.join(HERE, "pystylo_preferred.csv"), index=False)
res.words_avoided.rename_axis("word").reset_index(name="score").to_csv(
    os.path.join(HERE, "pystylo_avoided.csv"), index=False)

print(f"pystylo: {len(res.words_preferred)} preferred, {len(res.words_avoided)} avoided words\n")


def compare(label, py_series, stylo_csv):
    sty = pd.read_csv(os.path.join(HERE, stylo_csv))
    sty_score = {str(w): s for w, s in zip(sty["word"], sty["score"])}
    py_words, sty_words = set(py_series.index.astype(str)), set(sty_score)
    inter = py_words & sty_words
    jac = len(inter) / len(py_words | sty_words)
    print(f"=== {label} ===")
    print(f"  pystylo={len(py_words)}  stylo={len(sty_words)}  shared={len(inter)}  "
          f"Jaccard={jac:.3f}  (pystylo covers {len(inter)/len(sty_words):.1%} of stylo)")
    if inter:
        diffs = np.array([abs(py_series[w] - sty_score[w]) for w in inter])
        print(f"  max |score diff| on shared words = {diffs.max():.3e}")
        only_py = sorted(py_words - sty_words)[:8]
        only_sty = sorted(sty_words - py_words)[:8]
        if only_py:  print(f"  only in pystylo (sample): {only_py}")
        if only_sty: print(f"  only in stylo   (sample): {only_sty}")


compare("preferred (Shakespeare-distinctive)", res.words_preferred, "stylo_preferred.csv")
compare("avoided (Marlowe-distinctive)", res.words_avoided, "stylo_avoided.csv")

sp = pd.read_csv(os.path.join(HERE, "stylo_preferred.csv"))
print("\nstylo   preferred top 15:", list(sp["word"][:15]))
print("pystylo preferred top 15:", list(res.words_preferred.index[:15]))
