"""Corpus loading and tokenisation.

Mirrors stylo's ``txt.to.words`` / ``make.ngrams`` stage. The tokeniser here is
a first-pass approximation of stylo's per-language splitting rules; the exact
regexes are pinned down by the parity suite in ``tests/parity`` and should be
corrected *here* when a mismatch is found, never worked around downstream.
"""

from __future__ import annotations

import glob
import os
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

# Runs of Unicode letters only (drops digits, punctuation and whitespace).
# This is stylo's *plain* word rule (``txt.to.words``, used by
# ``corpus.lang = "English"``): "don't" -> ["don", "t"], "co-operate" ->
# ["co", "operate"], digits removed.
_WORD_SPLIT_DEFAULT = re.compile(r"[^\W\d_]+", re.UNICODE)

# stylo's "English.all"/"English.contr" preprocessing (txt.to.words.ext):
# protect clitic contractions (don't -> don^t) and normalise 2-5 hyphens to a
# standalone em-dash marker before splitting.
_CONTR = re.compile(r"([^\W\d_])'([tsdm]|ll|ve|em|im|re)\b", re.UNICODE)
_DASHES = re.compile(r"-{2,5}")

#: Known language keys. ``"English"`` (and any unrecognised key) uses the plain
#: letters-only rule. stylo's own default (``corpus.lang = NULL``) resolves to
#: ``"English.all"``, which keeps intra-word hyphens and clitic contractions;
#: ``"English.contr"`` keeps contractions but splits hyphens.
SUPPORTED_LANGS = ("English", "English.all", "English.contr", "Latin", "French", "German", "Polish")


def _split_words(text: str, lang: str) -> List[str]:
    """Split ``text`` (already lower-cased unless case is preserved) into word
    tokens using stylo's rule for ``lang``.

    * ``"English.all"``   — keep intra-word hyphens *and* clitic contractions
      (stylo's ``txt.to.words.ext`` default; this is what ``corpus.lang = NULL``
      resolves to in ``stylo()`` / ``classify()`` / ``oppose()``);
    * ``"English.contr"`` — keep contractions, split hyphens;
    * anything else (incl. ``"English"``) — letters only, splitting both.
    """
    key = lang.lower()
    if key not in ("english.all", "english.contr"):
        return _WORD_SPLIT_DEFAULT.findall(text)

    text = _CONTR.sub(r"\1^\2", text)          # don't -> don^t
    text = _DASHES.sub(" -- ", text)            # ---- -> standalone marker
    keep = "^-" if key == "english.all" else "^"
    tokens, cur = [], []
    for ch in text:
        if ch.isalpha() or ch in keep:
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur = []
    if cur:
        tokens.append("".join(cur))
    # drop tokens that are only hyphens (stylo's gsub("^[-]+$", "", ...))
    return [t for t in tokens if set(t) != {"-"}]


#: Markup modes accepted by :func:`delete_markup` (stylo's ``delete.markup``).
MARKUP_TYPES = ("plain", "xml", "xml.drama", "xml.notitles", "html")

_TEIHEADER_RE = re.compile(r"</tei[Hh]eader>")
_SPEAKER_RE = re.compile(r"<speaker>.*?</speaker>", re.DOTALL)
_NOTE_RE = re.compile(r"<note.*?</note>", re.DOTALL)
_HEAD_RE = re.compile(r"<head.*?</head>", re.DOTALL)
_ANCHOR_RE = re.compile(r"<a href.*?/a>", re.DOTALL)
_ANY_TAG_RE = re.compile(r"<.*?>", re.DOTALL)


def delete_markup(text: str, markup_type: str = "plain") -> str:
    """Strip XML/TEI or HTML markup from raw text before tokenising, mirroring
    stylo's ``delete.markup``.

    ``markup_type`` is one of :data:`MARKUP_TYPES`:

    * ``"plain"`` — return the text unchanged;
    * ``"xml"`` — drop everything through a ``</teiHeader>`` line, then remove
      ``<note>…</note>`` blocks and all remaining tags;
    * ``"xml.drama"`` — as ``"xml"`` plus removing ``<speaker>…</speaker>``;
    * ``"xml.notitles"`` — as ``"xml.drama"`` plus removing ``<head>…</head>``;
    * ``"html"`` — drop everything through a ``<body`` line, then remove anchor
      (``<a href…>…</a>``) blocks and all remaining tags.

    The header/body preamble is dropped by line (through the first match), as in
    stylo, so pass the raw file text (newlines intact).
    """
    if markup_type not in MARKUP_TYPES:
        raise ValueError(f"markup_type must be one of {MARKUP_TYPES}")
    if markup_type == "plain":
        return text

    lines = text.split("\n")
    if markup_type in ("xml", "xml.drama", "xml.notitles"):
        hit = next((i for i, ln in enumerate(lines) if _TEIHEADER_RE.search(ln)), None)
        if hit is not None:
            lines = lines[hit + 1:]
        s = " ".join(lines)
        if markup_type in ("xml.drama", "xml.notitles"):
            s = _SPEAKER_RE.sub("", s)
        s = _NOTE_RE.sub("", s)
        if markup_type == "xml.notitles":
            s = _HEAD_RE.sub("", s)
        return _ANY_TAG_RE.sub("", s)

    # html
    hit = next((i for i, ln in enumerate(lines) if "<body" in ln), None)
    if hit is not None:
        lines = lines[hit + 1:]
    s = " ".join(lines)
    s = _ANCHOR_RE.sub("", s)
    return _ANY_TAG_RE.sub("", s)


def tokenize(
    text: str,
    *,
    lang: str = "English.all",
    preserve_case: bool = False,
    features: str = "w",
    ngram_size: int = 1,
    markup: str = "plain",
) -> List[str]:
    """Turn a raw string into a list of feature tokens.

    Parameters follow stylo: ``features`` is ``"w"`` (words) or ``"c"``
    (characters); ``ngram_size`` groups consecutive tokens; ``preserve_case``
    keeps capitalisation (stylo default is to fold to lower case); ``markup``
    strips XML/TEI/HTML markup first (see :func:`delete_markup`).
    """
    if markup != "plain":
        text = delete_markup(text, markup)
    if not preserve_case:
        text = text.lower()

    if features == "w":
        tokens: List[str] = _split_words(text, lang)
    elif features == "c":
        # Character features: collapse runs of whitespace to a single space and
        # keep the rest verbatim. stylo has several character-handling options
        # (preserve.spaces etc.); this is the plain default and a parity TODO.
        tokens = list(re.sub(r"\s+", " ", text))
    else:
        raise ValueError("features must be 'w' (words) or 'c' (characters)")

    if ngram_size and ngram_size > 1:
        tokens = make_ngrams(tokens, ngram_size, features=features)
    return tokens


def make_ngrams(tokens: Sequence[str], n: int, *, features: str = "w") -> List[str]:
    """Combine consecutive tokens into n-grams (words joined by a space,
    characters concatenated), as stylo's ``make.ngrams`` does."""
    if n <= 1:
        return list(tokens)
    sep = " " if features == "w" else ""
    return [sep.join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


@dataclass
class Corpus:
    """A parsed corpus: an ordered mapping of document name -> token list."""

    texts: Dict[str, List[str]]

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def names(self) -> List[str]:
        return list(self.texts.keys())


def corpus_from_texts(mapping: Mapping[str, str], **tok) -> Corpus:
    """Build a :class:`Corpus` from a ``{name: raw_text}`` mapping."""
    return Corpus({name: tokenize(raw, **tok) for name, raw in mapping.items()})


def sample_corpus(
    corpus: "Corpus",
    sample_size: int,
    *,
    sampling: str = "normal",
    overlap: int = 0,
    number_of_samples: Optional[int] = None,
    random_state: Optional[int] = None,
) -> "Corpus":
    """Split each document into fixed-length samples, as stylo's sampling does.

    ``sampling="normal"`` takes consecutive blocks of ``sample_size`` tokens
    (step ``sample_size - overlap``), dropping a short final remainder.
    ``sampling="random"`` draws ``number_of_samples`` blocks per document (without
    replacement where possible), seeded by ``random_state``.

    Each sample is named ``"<doc>_<i>"``, so the class label (the text before the
    first underscore) is preserved. Documents shorter than ``sample_size`` yield
    no samples.
    """
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if sampling not in ("normal", "random"):
        raise ValueError("sampling must be 'normal' or 'random'")
    step = max(1, sample_size - overlap)
    rng = random.Random(random_state)

    out: Dict[str, List[str]] = {}
    for name, toks in corpus.texts.items():
        if len(toks) < sample_size:
            continue
        starts = [i * step for i in range((len(toks) - sample_size) // step + 1)]
        if sampling == "random":
            k = number_of_samples or len(starts)
            starts = sorted(rng.sample(starts, k)) if k <= len(starts) else [
                rng.choice(starts) for _ in range(k)
            ]
        for idx, s in enumerate(starts, 1):
            out[f"{name}_{idx}"] = toks[s : s + sample_size]

    if not out:
        raise ValueError(f"no document is at least sample_size={sample_size} tokens long")
    return Corpus(out)


def load_corpus(
    directory: str,
    *,
    pattern: str = "*.txt",
    encoding: str = "utf-8",
    **tok,
) -> Corpus:
    """Load every text file matching ``pattern`` in ``directory``.

    Document names are the file names without extension. Files are read in
    sorted order so results are deterministic.
    """
    texts: Dict[str, List[str]] = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding=encoding) as fh:
            texts[name] = tokenize(fh.read(), **tok)
    if not texts:
        raise FileNotFoundError(f"no files matching {pattern!r} in {directory!r}")
    return Corpus(texts)
