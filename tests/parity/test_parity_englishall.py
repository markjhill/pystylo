"""Parity for pystylo's DEFAULT tokeniser (stylo's ``corpus.lang = "English.all"``).

The main parity suite pins ``lang="English"`` because its fixtures were generated
that way. These fixtures come from a tiny corpus rich in hyphenated compounds and
clitic contractions, generated with stylo's *default* ``English.all`` — so they lock
pystylo's default behaviour (keep ``self-evident`` whole, rewrite ``don't`` -> ``don^t``)
against R stylo. See ``generate_fixtures.R`` (the ``corpus_ea`` / ``ea_*`` block).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

import pystylo

HERE = os.path.dirname(__file__)
FIX = os.path.join(HERE, "fixtures")
CORPUS_EA = os.path.join(HERE, "corpus_ea")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(FIX, "MFW_EA.txt")),
    reason="English.all fixtures not generated; run tests/parity/generate_fixtures.R",
)


def _mfw_ea() -> int:
    with open(os.path.join(FIX, "MFW_EA.txt")) as fh:
        return int(fh.read().strip())


def _py_table():
    # No lang= -> pystylo's default, which must be English.all (matching stylo).
    return pystylo.stylo(corpus_dir=CORPUS_EA, mfw_min=1, mfw_max=_mfw_ea(),
                         distance=None).table_with_mfw


def test_default_tokeniser_keeps_hyphens_and_contractions():
    cols = set(_py_table().columns)
    # hyphenated compounds kept whole, and clitics rewritten with the caret marker
    assert "self-evident" in cols and "well-known" in cols
    assert any(c in cols for c in ("it^s", "she^s", "don^t"))
    # the split forms must NOT appear (they would under the plain "English" rule)
    assert "evident" not in cols and "operate" not in cols


def test_englishall_freq_table_matches():
    mfw = _mfw_ea()
    ref = pd.read_csv(os.path.join(FIX, f"ea_freq_table_mfw{mfw}.csv"), index_col=0)
    res = _py_table()
    common = [c for c in ref.columns if c in res.columns]
    assert len(common) / len(ref.columns) >= 0.9, (
        "English.all tokenisation diverges from stylo (feature coverage)"
    )
    r = ref.loc[res.index, common].values
    p = res.loc[res.index, common].values
    ratio = np.where(p == 0, np.nan, r / np.where(p == 0, np.nan, p))
    scale = np.nanmedian(ratio)
    assert np.allclose(r, p * scale, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("rname,pyname", [("delta", "delta"), ("wurzburg", "wurzburg")])
def test_englishall_distance_matches(rname, pyname):
    mfw = _mfw_ea()
    ref = pd.read_csv(os.path.join(FIX, f"ea_{rname}_mfw{mfw}.csv"), index_col=0)
    d = pystylo.distance_matrix(_py_table(), pyname)
    docs = list(d.index)
    assert np.allclose(ref.loc[docs, docs].values, d.loc[docs, docs].values,
                       atol=1e-6, rtol=1e-4), f"{rname} diverges from stylo (English.all)"
