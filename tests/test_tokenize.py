"""Tokeniser modes mirroring stylo's txt.to.words / txt.to.words.ext.

stylo's ``corpus.lang = NULL`` default resolves to ``English.all``, which keeps
intra-word hyphens and clitic contractions; the plain ``English`` rule splits
both. Getting this wrong shifts the MFW boundary and perturbs relative
frequencies (see validation/federalist, where it flips the borderline No. 52).
"""

from pystylo.corpus import tokenize


def test_english_splits_hyphens_and_contractions():
    assert tokenize("co-operate", lang="English") == ["co", "operate"]
    assert tokenize("fellow-citizens", lang="English") == ["fellow", "citizens"]
    assert tokenize("don't", lang="English") == ["don", "t"]


def test_english_all_keeps_hyphens_and_contractions():
    assert tokenize("co-operate", lang="English.all") == ["co-operate"]
    assert tokenize("commander-in-chief", lang="English.all") == ["commander-in-chief"]
    # clitic contractions are protected with a caret marker (stylo behaviour)
    assert tokenize("don't", lang="English.all") == ["don^t"]
    # a standalone dash is not a token
    assert tokenize("war -- peace", lang="English.all") == ["war", "peace"]


def test_english_contr_keeps_contractions_but_splits_hyphens():
    assert tokenize("co-operate", lang="English.contr") == ["co", "operate"]
    assert tokenize("don't", lang="English.contr") == ["don^t"]


def test_digits_are_separators_in_all_modes():
    for lang in ("English", "English.all", "English.contr"):
        assert tokenize("word1word", lang=lang) == ["word", "word"]
