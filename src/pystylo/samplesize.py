"""Sample-size diagnostics, mirroring stylo's ``samplesize.penalize`` and its
``plot.sample.size`` method.

For each tested text we draw ``iterations`` random samples of each size in
``sample_size_coverage`` and classify them (Delta) against the other texts at a
range of MFW settings, recording two curves per MFW setting:

  * **accuracy** — the fraction of samples attributed to the text's own class;
  * **diversity** — Simpson's index of the predicted-class distribution
    (stylo's ``get.dispersion``: ``sum(n(n-1)) / (N(N-1))``).

This is a Monte-Carlo diagnostic, so it is behavioural (seed it with
``random_state``), not bit-for-bit identical to stylo. Feature ranking is over the
whole corpus (stylo's ``make.frequency.list``), and classification is 1-nearest
-neighbour Delta with z-scores from the training texts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .corpus import Corpus, corpus_from_texts, load_corpus
from .frequencies import rank_features

CorpusArg = Union[Corpus, str, Mapping[str, str]]


@dataclass
class SampleSizeResult:
    """Result of :func:`sample_size_penalize`.

    ``accuracy`` and ``diversity`` map each tested text to a DataFrame indexed by
    MFW setting (``mfw_100`` …) with one column per sample size.
    """

    accuracy: Dict[str, pd.DataFrame]
    diversity: Dict[str, pd.DataFrame]
    test_texts: List[str]
    sample_sizes: List[int]
    mfw: List[int]
    params: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"SampleSizeResult(texts={len(self.test_texts)}, "
            f"sizes={self.sample_sizes[0]}..{self.sample_sizes[-1]}, mfw={self.mfw})"
        )


def _label(name) -> str:
    return str(name).split("_", 1)[0]


def _coerce(corpus, corpus_dir, texts, tok) -> Corpus:
    if corpus is not None:
        return corpus if isinstance(corpus, Corpus) else corpus_from_texts(corpus, **tok)
    if corpus_dir is not None:
        return load_corpus(corpus_dir, **tok)
    if texts is not None:
        return corpus_from_texts(texts, **tok)
    raise ValueError("provide one of: corpus, corpus_dir, texts")


def _freq_vector(tokens: Sequence[str], wordlist: List[str]) -> np.ndarray:
    """Relative frequencies (percent) of ``wordlist`` features in ``tokens``."""
    n = len(tokens)
    if n == 0:
        return np.zeros(len(wordlist), dtype=float)
    counts = Counter(tokens)
    return np.array([counts.get(w, 0) / n * 100.0 for w in wordlist], dtype=float)


def _simpson(counts: np.ndarray) -> float:
    """Simpson's index as stylo computes it: sum(n(n-1)) / (N(N-1))."""
    counts = np.asarray(counts, dtype=float)
    N = counts.sum()
    if N <= 1:
        return 0.0
    return float((counts * (counts - 1.0)).sum() / (N * (N - 1.0)))


def sample_size_penalize(
    corpus: Optional[Corpus] = None,
    *,
    corpus_dir: Optional[str] = None,
    texts: Optional[Mapping[str, str]] = None,
    mfw: Sequence[int] = (100, 200, 500),
    sample_size_coverage: Sequence[int] = range(100, 10001, 100),
    iterations: int = 100,
    sample_with_replacement: bool = False,
    method: str = "delta",
    list_cutoff: int = 1000,
    test_texts: Optional[Sequence[str]] = None,
    random_state: Optional[int] = None,
    analyzed_features: str = "w",
    ngram_size: int = 1,
    lang: str = "English.all",
    preserve_case: bool = False,
) -> SampleSizeResult:
    """Estimate how sample size affects attribution, after stylo's
    ``samplesize.penalize`` (Delta classifier).

    Provide the corpus as a :class:`Corpus`, ``corpus_dir`` or ``texts``. For each
    tested text (all of them unless ``test_texts`` is given), and each sample size,
    ``iterations`` random samples are drawn and classified against the other texts.
    Returns a :class:`SampleSizeResult`.
    """
    if method != "delta":
        raise NotImplementedError("sample_size_penalize currently supports method='delta'")

    tok = dict(features=analyzed_features, ngram_size=ngram_size, lang=lang, preserve_case=preserve_case)
    cp = _coerce(corpus, corpus_dir, texts, tok)

    names = list(cp.texts.keys())
    if len(names) < 2:
        raise ValueError("sample_size_penalize needs at least two texts")
    wordlist = rank_features(cp)[:list_cutoff]
    mfw = [int(m) for m in mfw]
    sizes = [int(s) for s in sample_size_coverage]
    targets = list(test_texts) if test_texts is not None else names
    rng = np.random.default_rng(random_state)

    # Pre-compute each text's full-wordlist relative-frequency vector.
    vectors = {n: _freq_vector(cp.texts[n], wordlist) for n in names}
    n_feat = len(wordlist)

    accuracy: Dict[str, pd.DataFrame] = {}
    diversity: Dict[str, pd.DataFrame] = {}
    idx = [f"mfw_{m}" for m in mfw]

    for text in targets:
        if text not in cp.texts:
            raise KeyError(f"test text {text!r} not in corpus")
        true = _label(text)
        train_names = [n for n in names if n != text]
        train_labels = [_label(n) for n in train_names]
        classes = sorted(set(train_labels))
        train_mat = np.vstack([vectors[n] for n in train_names])
        tgt_tokens = cp.texts[text]

        acc = np.full((len(mfw), len(sizes)), np.nan)
        div = np.full((len(mfw), len(sizes)), np.nan)
        for si, S in enumerate(sizes):
            if not sample_with_replacement and S > len(tgt_tokens):
                raise ValueError(
                    f"sample size {S} exceeds the {len(tgt_tokens)} tokens of {text!r}; "
                    "lower sample_size_coverage or set sample_with_replacement=True"
                )
            test_mat = np.vstack([
                _freq_vector(
                    rng.choice(tgt_tokens, size=S, replace=sample_with_replacement),
                    wordlist,
                )
                for _ in range(iterations)
            ])
            for fi, f in enumerate(mfw):
                ff = min(f, n_feat)
                tr = train_mat[:, :ff]
                te = test_mat[:, :ff]
                mu = tr.mean(axis=0)
                sd = tr.std(axis=0, ddof=1)
                sd[sd == 0] = 1.0
                ztr = (tr - mu) / sd
                zte = (te - mu) / sd
                nn = cdist(zte, ztr, metric="cityblock").argmin(axis=1)
                preds = [train_labels[j] for j in nn]
                counts = Counter(preds)
                cvec = np.array([counts.get(c, 0) for c in classes], dtype=float)
                acc[fi, si] = counts.get(true, 0) / iterations
                div[fi, si] = _simpson(cvec)

        accuracy[text] = pd.DataFrame(acc, index=idx, columns=sizes)
        diversity[text] = pd.DataFrame(div, index=idx, columns=sizes)

    return SampleSizeResult(
        accuracy=accuracy, diversity=diversity, test_texts=targets,
        sample_sizes=sizes, mfw=mfw,
        params=dict(iterations=iterations, method=method,
                    sample_with_replacement=sample_with_replacement, list_cutoff=list_cutoff),
    )


def _smooth(y: np.ndarray, frac: float = 0.2) -> np.ndarray:
    """Light moving-average smoother (stand-in for R's lowess trendline)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return y
    win = max(3, int(round(frac * n)) | 1)  # odd window
    win = min(win, n if n % 2 else n - 1)
    pad = win // 2
    padded = np.pad(y, pad, mode="edge")
    kernel = np.ones(win) / win
    return np.convolve(padded, kernel, mode="valid")


def plot_sample_size(
    result: SampleSizeResult,
    *,
    target: Optional[Union[str, int]] = None,
    variable: str = "diversity",
    trendline: bool = True,
    observations: bool = False,
    ax=None,
):
    """Plot one text's sample-size curves (one line per MFW setting), after stylo's
    ``plot.sample.size``. ``variable`` is ``"diversity"`` or ``"accuracy"``."""
    import matplotlib.pyplot as plt

    if variable not in ("diversity", "accuracy"):
        raise ValueError("variable must be 'diversity' or 'accuracy'")
    data_map = result.diversity if variable == "diversity" else result.accuracy

    if target is None:
        target = result.test_texts[0]
    elif isinstance(target, int):
        target = result.test_texts[target]
    df = data_map[target]
    sizes = [int(c) for c in df.columns]

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    n = df.shape[0]
    cmap = plt.get_cmap("viridis")
    for i, (name, row) in enumerate(df.iterrows()):
        color = cmap(i / max(1, n - 1))
        vals = row.values.astype(float)
        if observations:
            ax.scatter(sizes, vals, s=12, color=color, alpha=0.5)
        ax.plot(sizes, _smooth(vals) if trendline else vals, color=color, lw=2, label=str(name))

    ax.set_ylim(0, 1)
    ax.set_xlabel("sample size")
    ax.set_ylabel("Simpson's index" if variable == "diversity" else "classification accuracy")
    pretty = "Simpson's diversity" if variable == "diversity" else "classification accuracy"
    ax.set_title(f"{target} ({pretty})")
    ax.legend(frameon=False, fontsize=8)
    ax.figure.tight_layout()
    return ax.figure
