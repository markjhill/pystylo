"""pystylo: a Python port of the R package ``stylo`` for computational stylometry.

A derivative work of stylo (Eder, Rybicki, Kestemont & Pielström), released
under GPL-3.0-or-later. See the NOTICE file for attribution and citation.
"""

from __future__ import annotations

from .corpus import Corpus, corpus_from_texts, load_corpus, make_ngrams, tokenize
from .distances import DISTANCES, distance_matrix
from .frequencies import cull, frequency_table, select_mfw, zscores
from .analysis import StyloResult, stylo

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__",
    "stylo",
    "StyloResult",
    "Corpus",
    "tokenize",
    "make_ngrams",
    "load_corpus",
    "corpus_from_texts",
    "frequency_table",
    "select_mfw",
    "cull",
    "zscores",
    "distance_matrix",
    "DISTANCES",
]
