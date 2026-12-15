# Cross-language parity tests (R `stylo` ↔ pystylo)

These tests guard the point of the whole project: that pystylo produces the
**same numbers** as the R package for the same inputs and parameters, so that
workflows and results published for stylo carry over.

## How it works

1. `generate_fixtures.R` runs the R package `stylo` on the sample corpus in
   [`corpus/`](corpus) and writes reference outputs (the frequency table and a
   distance matrix per measure) as CSV files into `fixtures/`.
2. `test_parity.py` loads those fixtures and compares them, within tolerance,
   to pystylo's output for the identical corpus and parameters.

The fixtures are committed to the repo, so the Python parity tests run in CI
and on student machines **without** needing R installed. R is only needed to
(re)generate the fixtures.

## Regenerating the fixtures

Requires R with the `stylo` package:

```r
install.packages("stylo")
```

Then, from this directory:

```bash
Rscript generate_fixtures.R
```

On Windows, if `Rscript` is not on PATH:

```powershell
& "C:\Program Files\R\R-4.3.2\bin\Rscript.exe" generate_fixtures.R
```

Running the Python side:

```bash
pip install -e ".[dev]"
pytest tests/parity -v
```

## Reading failures

A failure here is the harness doing its job: it has found a place where
pystylo and stylo diverge — a tokenisation rule, a ranking tie-break, a scaling
convention, a standard-deviation denominator. Fix it in the pystylo source
(the divergent step is noted in the relevant module's docstring), regenerate
nothing, and re-run. Do **not** adjust the tolerance to make a real mismatch
pass.
