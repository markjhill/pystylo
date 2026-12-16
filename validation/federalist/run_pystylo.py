"""Classify the 12 disputed Federalist papers with pystylo, using the same settings
as run_stylo.R, and compare predictions against R stylo paper-for-paper."""
import os

import pandas as pd

import pystylo

ROOT = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(ROOT, "corpus")

rows = []
for method in ["delta", "svm", "nsc"]:
    res = pystylo.classify(
        os.path.join(CORPUS, "train"),
        os.path.join(CORPUS, "test"),
        mfw_min=300, mfw_max=300, distance="delta", method=method,
        culling_min=0, culling_max=100,
        analyzed_features="w", ngram_size=1, preserve_case=False,
    )
    for sample, pred in res.predicted.items():
        rows.append({"sample": sample, "method": method, "predicted": pred})

py = pd.DataFrame(rows)
py.to_csv(os.path.join(ROOT, "pystylo_predictions.csv"), index=False)

# Compare against R stylo.
r = pd.read_csv(os.path.join(ROOT, "stylo_predictions.csv"))
merged = r.merge(py, on=["sample", "method"], suffixes=("_stylo", "_pystylo"))
merged["match"] = merged["predicted_stylo"] == merged["predicted_pystylo"]

print("=== pystylo vs R stylo (per paper, per method) ===")
with pd.option_context("display.max_rows", None, "display.width", 120):
    print(merged.to_string(index=False))

print("\nAgreement with R stylo by method:")
print(merged.groupby("method")["match"].mean())

# Majority vote across the three methods (per paper), each tool.
def majority(df, col):
    return df.groupby("sample")[col].agg(lambda s: s.value_counts().idxmax())

maj = pd.DataFrame({
    "stylo_majority": majority(merged, "predicted_stylo"),
    "pystylo_majority": majority(merged, "predicted_pystylo"),
})
maj["agree"] = maj["stylo_majority"] == maj["pystylo_majority"]
print("\n=== majority across delta/svm/nsc ===")
print(maj.to_string())
print("\nMadison as majority — stylo:",
      (maj["stylo_majority"] == "Madison").sum(), "/ 12;  pystylo:",
      (maj["pystylo_majority"] == "Madison").sum(), "/ 12")
