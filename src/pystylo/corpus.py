"""Corpus loading and tokenisation.

Mirrors stylo's ``txt.to.words`` / ``make.ngrams`` stage. The tokeniser here is
a first-pass approximation of stylo's per-language splitting rules; the exact
regexes are pinned down by the parity suite in ``tests/parity`` and should be
corrected *here* when a mismatch is found, never worked around downstream.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

# Runs of Unicode letters only (drops digits, punctuation and whitespace).
# This matches stylo's default English word tokenisation closely enough for a
# first cut: "don't" -> ["don", "t"], digits removed. See parity notes.
_WORD_SPLIT_DEFAULT = re.compile(r"[^\W\d_]+", re.UNICODE)

#: Known language keys. Only the default splitting rule is wired up so far;
#: language-specific rules (contractions, etc.) are a parity TODO.
SUPPORTED_LANGS = ("English", "English.all", "Latin", "French", "German", "Polish")


def tokenize(
    text: str,
    *,
    lang: str = "English",
    preserve_case: bool = False,
    features: str = "w",
    ngram_size: int = 1,
) -> List[str]:
    """Turn a raw string into a list of feature tokens.

    Parameters follow stylo: ``features`` is ``"w"`` (words) or ``"c"``
    (characters); ``ngram_size`` groups consecutive tokens; ``preserve_case``
    keeps capitalisation (stylo default is to fold to lower case).
    """
    if not preserve_case:
        text = text.lower()

    if features == "w":
        tokens: List[str] = _WORD_SPLIT_DEFAULT.findall(text)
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
