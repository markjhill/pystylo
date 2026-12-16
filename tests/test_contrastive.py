"""Unit tests for contrastive analysis: oppose() and the Zeta family."""

from __future__ import annotations

import pandas as pd
import pytest

import pystylo
from pystylo.corpus import Corpus


def _comparison() -> pd.DataFrame:
    return pd.DataFrame(
        {"primary": [90.0, 10.0, 70.0, 0.0], "secondary": [20.0, 65.0, 68.0, 12.0]},
        index=["alpha", "beta", "near", "eta"],
    )


def test_zeta_craig_direction_and_threshold():
    pref, avoid = pystylo.zeta_craig(_comparison(), 0.1)
    # alpha strongly preferred, beta strongly avoided; "near" (diff 0.02) filtered out.
    assert list(pref.index) == ["alpha"]
    assert list(avoid.index) == ["beta", "eta"]
    assert pref["alpha"] == pytest.approx(0.70)


def test_zeta_eder_drops_one_sided_features():
    # eta appears only in the secondary set -> diff == -1 -> excluded by Eder.
    pref, avoid = pystylo.zeta_eder(_comparison(), 0.1)
    assert "eta" not in avoid.index
    assert list(pref.index) == ["alpha"]
    assert "beta" in avoid.index


def test_zeta_chisquare_returns_statistics():
    pref, avoid = pystylo.zeta_chisquare(_comparison())
    # scores are chi-square statistics (positive), sorted descending.
    assert (pref >= 0).all() and (avoid >= 0).all()
    assert list(pref) == sorted(pref, reverse=True)
    assert "alpha" in pref.index


def test_oppose_end_to_end_direction():
    # Build two sets whose slices clearly differ on a marker word.
    primary = Corpus(
        {f"P_{i}": (["markerx"] + ["common"] * 40) for i in range(6)}
    )
    secondary = Corpus(
        {f"S_{i}": (["markery"] + ["common"] * 40) for i in range(6)}
    )
    res = pystylo.oppose(
        primary, secondary, method="craig", slice_length=20, rare_threshold=2
    )
    assert isinstance(res, pystylo.OpposeResult)
    assert "markerx" in res.preferred
    assert "markery" in res.avoided
    assert set(res.comparison.columns) == {"primary", "secondary"}


def test_oppose_accepts_method_aliases():
    primary = Corpus({f"P_{i}": (["x"] + ["c"] * 30) for i in range(5)})
    secondary = Corpus({f"S_{i}": (["y"] + ["c"] * 30) for i in range(5)})
    res = pystylo.oppose(primary, secondary, method="chisquare.zeta", slice_length=10)
    assert res.method == "chisquare"
