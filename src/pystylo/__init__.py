"""pystylo: a Python port of the R package ``stylo`` for computational stylometry.

A derivative work of stylo (Eder, Rybicki, Kestemont & Pielström), released
under GPL-3.0-or-later. See the NOTICE file for attribution and citation.
"""

from __future__ import annotations

from .corpus import (
    Corpus,
    corpus_from_texts,
    delete_markup,
    load_corpus,
    make_ngrams,
    sample_corpus,
    tokenize,
)
from .distances import DISTANCES, distance_matrix, distances_from_matrices
from .encoding import EncodingReport, change_encoding, check_encoding
from .frequencies import (
    cull,
    frequency_table,
    rank_features,
    select_mfw,
    table_for_features,
    zscores,
)
from .analysis import StyloResult, stylo
from .classification import (
    ClassificationResult,
    CVResult,
    ImpostersOptimization,
    PerformanceMeasures,
    classify,
    cross_validate,
    imposters,
    imposters_optimize,
    performance_measures,
    rolling_classify,
    rolling_delta,
)
from .plotting import plot_cv_accuracy, plot_dendrogram, plot_mds, plot_pca
from .samplesize import SampleSizeResult, plot_sample_size, sample_size_penalize
from .consensus import (
    BCTResult,
    bootstrap_consensus,
    network_edges,
    network_nodes,
    plot_bct,
    write_gexf,
)
from .stopwords import PRONOUNS, delete_stop_words, stylo_pronouns
from .contrastive import (
    OpposeResult,
    oppose,
    zeta_chisquare,
    zeta_craig,
    zeta_eder,
)
from .datasets import load_galbraith, load_lee, load_novels
from .gui import build_gui, gui

__version__ = "0.1.0.dev0"

__all__ = [
    "__version__",
    "stylo",
    "StyloResult",
    "Corpus",
    "tokenize",
    "delete_markup",
    "make_ngrams",
    "load_corpus",
    "corpus_from_texts",
    "sample_corpus",
    "check_encoding",
    "change_encoding",
    "EncodingReport",
    "frequency_table",
    "select_mfw",
    "cull",
    "zscores",
    "rank_features",
    "table_for_features",
    "distance_matrix",
    "distances_from_matrices",
    "DISTANCES",
    "classify",
    "cross_validate",
    "rolling_classify",
    "rolling_delta",
    "imposters",
    "imposters_optimize",
    "ImpostersOptimization",
    "ClassificationResult",
    "CVResult",
    "performance_measures",
    "PerformanceMeasures",
    "plot_dendrogram",
    "plot_pca",
    "plot_mds",
    "plot_cv_accuracy",
    "sample_size_penalize",
    "plot_sample_size",
    "SampleSizeResult",
    "bootstrap_consensus",
    "plot_bct",
    "BCTResult",
    "network_nodes",
    "network_edges",
    "write_gexf",
    "PRONOUNS",
    "stylo_pronouns",
    "delete_stop_words",
    "oppose",
    "OpposeResult",
    "zeta_craig",
    "zeta_eder",
    "zeta_chisquare",
    "load_galbraith",
    "load_lee",
    "load_novels",
    "gui",
    "build_gui",
]
