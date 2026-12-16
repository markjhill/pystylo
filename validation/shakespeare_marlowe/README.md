# Shakespeare vs Marlowe — contrastive analysis (Craig's Zeta)

This showcase exercises the **contrastive** side of stylo — `oppose()` and the Zeta
family — the way Craig & Kinney used Zeta to separate Shakespeare's vocabulary from his
contemporaries. It compares pystylo's `oppose` against R stylo's on the same corpus.

## Corpus (bundled, public domain)

Three plays each, from Project Gutenberg (original boilerplate stripped; see
`fetch_corpus.py`):

| set | plays | Gutenberg IDs |
|---|---|---|
| primary — **Shakespeare** | Hamlet, Julius Caesar, Macbeth | 2265, 2263, 2264 |
| secondary — **Marlowe** | Doctor Faustus, Edward the Second, Tamburlaine (Pt 1) | 811, 20288, 1094 |

## Method

Craig's Zeta via `oppose` with stylo's defaults: 3000-token slices, no overlap, the
`English.all` tokenizer. A feature's score in a set is the **percentage of that set's
slices** in which it occurs; Craig's Zeta is `(primary% − secondary%) / 100`. Words
scoring above the threshold are *preferred* (Shakespeare-distinctive); below, *avoided*
(Marlowe-distinctive).

## Reproduce

```bash
python -I fetch_corpus.py        # download + clean the plays into corpus/
Rscript run_stylo.R              # stylo oppose() -> stylo_preferred.csv, stylo_avoided.csv
python run_pystylo.py            # pystylo oppose(); compares against stylo
```

## Result

pystylo's `oppose` reproduces R stylo's Craig's Zeta **exactly**:

| list | pystylo | stylo | shared (Jaccard) | max \|score diff\| |
|---|:--:|:--:|:--:|:--:|
| preferred (Shakespeare) | 1122 | 1122 | 1.000 | 5×10⁻¹⁶ |
| avoided (Marlowe) | 1474 | 1474 | 1.000 | 5×10⁻¹⁶ |

The two tools select the **same word sets** and assign the **same Zeta scores** to machine
precision. The only difference is the ordering *within* a block of tied scores (many words
sit at ±1.0 — present in every slice of one set and none of the other); the sets and scores
are identical. See `stylo_preferred.csv` / `pystylo_preferred.csv` (and the `*_avoided`
pair) for the full lists.

### A note on the texts

The Shakespeare editions are First Folio **original spelling** (`vs`, `selfe`, `giue`,
`vp`), whereas the Marlowe editions are modernised, so Zeta's top discriminators include
orthographic variants as well as vocabulary. That is a property of these particular
public-domain editions, not of the method. It does not affect what this showcase tests —
both tools read identical files, so it is a like-for-like check that pystylo's `oppose`
reproduces stylo's. A spelling-controlled authorship study would first normalise
orthography.

`_raw/` (the unmodified Gutenberg downloads) is git-ignored; the cleaned play texts in
`corpus/` are public domain in the United States.
