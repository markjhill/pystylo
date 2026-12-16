# Validation — stylo's `novels` corpus

Reproduces the example corpus bundled *with* R `stylo`: nine public-domain
19th-century novels — Jane Austen (*Emma*, *Pride and Prejudice*, *Sense and
Sensibility*) and the three Brontë sisters (Anne: *Agnes Grey*, *Tenant*; Charlotte:
*Jane Eyre*, *The Professor*, *Villette*; Emily: *Wuthering Heights*). Because this is
the package authors' own demonstration data, their published cluster/consensus result
is the natural reference.

## Corpus

`corpus/` is written straight from stylo's `data(novels)` by `run_stylo.R`, one file per
novel (`Author_Title.txt`). The texts are public domain.

## Method & result

Both tools load the identical `corpus/`, build the 100-MFW relative-frequency table,
and compute distance matrices; `run_stylo.R` and `run_pystylo.py`.

**Distance matrices are identical to machine precision:**

| measure (100 MFW) | max \|pystylo − stylo\| |
|---|---|
| Delta | 4.9 × 10⁻¹⁵ |
| Würzburg (Cosine Delta) | 4.4 × 10⁻¹⁵ |

**Bootstrap consensus tree** (Würzburg, 50/100/150 MFW): every author's novels form a
clade with full support, the three Brontës group together, and Austen sits apart —
matching stylo's result.

| author | novels | recovered as a clade? |
|---|:--:|:--:|
| Austen | 3 | ✅ (support 1.00) |
| C. Brontë | 3 | ✅ (support 1.00) |
| A. Brontë | 2 | ✅ (support 1.00) |

Figures: `stylo_dendrogram.png` vs `pystylo_dendrogram.png` (Ward, Würzburg, 100 MFW)
and `pystylo_bct.png` (the consensus tree). This validates `stylo()`, the Delta/Würzburg
distances, `plot_dendrogram` and `bootstrap_consensus` against the package authors' own
example.
