"""The ``stylo()`` entry point: tie the frequency pipeline and a distance
measure together, mirroring the R function of the same name.

This first version returns the frequency tables and distance matrix. Ordination
(CA / PCA / MDS) and the bootstrap consensus tree (BCT) are on the roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Mapping, Optional

import pandas as pd

from .corpus import Corpus, corpus_from_texts, load_corpus
from .distances import distance_matrix
from .frequencies import cull, frequency_table, select_mfw


@dataclass
class StyloResult:
    """Output of :func:`stylo`, loosely matching the object stylo returns."""

    frequencies_full: pd.DataFrame
    table_with_mfw: pd.DataFrame
    distance_table: Optional[pd.DataFrame]
    features: List[str]
    params: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        n_docs, n_feat = self.table_with_mfw.shape
        return (
            f"StyloResult(documents={n_docs}, features={n_feat}, "
            f"distance={self.params.get('distance')!r})"
        )


def stylo(
    *,
    corpus: Optional[Corpus] = None,
    corpus_dir: Optional[str] = None,
    texts: Optional[Mapping[str, str]] = None,
    mfw_min: int = 100,
    mfw_max: int = 100,
    culling_min: float = 0,
    culling_max: float = 100,
    distance: Optional[str] = "delta",
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
    relative: bool = True,
) -> StyloResult:
    """Run the core stylo pipeline.

    Provide exactly one corpus source: a parsed :class:`Corpus` (``corpus``), a
    directory of text files (``corpus_dir``), or a ``{name: raw_text}`` mapping
    (``texts``). Parameter names mirror the R package (dots become underscores).

    Pipeline: tokenise -> relative-frequency table -> culling -> MFW band ->
    distance matrix. Set ``distance=None`` to skip the distance step.
    """
    sources = [s for s in (corpus, corpus_dir, texts) if s is not None]
    if len(sources) != 1:
        raise ValueError("provide exactly one of: corpus, corpus_dir, texts")

    tok = dict(
        features=analyzed_features,
        ngram_size=ngram_size,
        lang=lang,
        preserve_case=preserve_case,
    )
    if corpus is None:
        corpus = (
            load_corpus(corpus_dir, **tok)
            if corpus_dir is not None
            else corpus_from_texts(texts, **tok)
        )

    freqs = frequency_table(corpus, relative=relative)
    culled = cull(freqs, culling_min, culling_max)
    table = select_mfw(culled, mfw_min, mfw_max)
    dmat = distance_matrix(table, distance) if distance else None

    return StyloResult(
        frequencies_full=freqs,
        table_with_mfw=table,
        distance_table=dmat,
        features=list(table.columns),
        params=dict(
            mfw_min=mfw_min,
            mfw_max=mfw_max,
            culling_min=culling_min,
            culling_max=culling_max,
            distance=distance,
            analyzed_features=analyzed_features,
            ngram_size=ngram_size,
            lang=lang,
            preserve_case=preserve_case,
        ),
    )
