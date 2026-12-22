"""Corpus encoding helpers, mirroring stylo's ``check.encoding`` and
``change.encoding``.

``check_encoding`` guesses each file's encoding and reports the dominant one plus
any outliers; ``change_encoding`` rewrites a folder of texts in a target encoding.

Encoding *detection* uses :mod:`charset_normalizer` when it is installed (the
optional ``pystylo[encoding]`` extra; it is also a common transitive dependency),
falling back to a BOM / UTF-8 / Latin-1 heuristic otherwise. Detection is therefore
behavioural, not bit-identical to R stylo's ``readr::guess_encoding``.
"""

from __future__ import annotations

import glob
import os
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional


def _guess_encoding(raw: bytes) -> str:
    """Return a Python codec name guessed for ``raw`` bytes."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(raw).best()
        if best is not None and best.encoding:
            return best.encoding
    except Exception:
        pass
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return "iso-8859-1"


@dataclass
class EncodingReport:
    """Result of :func:`check_encoding`.

    ``per_file`` maps file name -> guessed encoding; ``dominant`` is the most
    common encoding across the corpus.
    """

    per_file: Dict[str, str]
    dominant: str

    @property
    def consistent(self) -> bool:
        """True if every file shares one encoding."""
        return len(set(self.per_file.values())) <= 1

    @property
    def outliers(self) -> Dict[str, str]:
        """Files whose encoding differs from :attr:`dominant`."""
        return {f: e for f, e in self.per_file.items() if e != self.dominant}


def check_encoding(corpus_dir: str, *, pattern: str = "*.txt") -> EncodingReport:
    """Guess the encoding of every file matching ``pattern`` in ``corpus_dir``.

    Returns an :class:`EncodingReport`. Mirrors stylo's ``check.encoding``
    (which reports the dominant encoding and flags inconsistencies).
    """
    files = sorted(glob.glob(os.path.join(corpus_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {corpus_dir!r}")
    per_file: Dict[str, str] = {}
    for path in files:
        with open(path, "rb") as fh:
            per_file[os.path.basename(path)] = _guess_encoding(fh.read())
    dominant = Counter(per_file.values()).most_common(1)[0][0]
    return EncodingReport(per_file, dominant)


def change_encoding(
    corpus_dir: str,
    out_dir: str,
    *,
    to: str = "utf-8",
    from_encoding: Optional[str] = None,
    pattern: str = "*.txt",
    errors: str = "strict",
) -> str:
    """Rewrite every file matching ``pattern`` in ``corpus_dir`` into ``out_dir``
    using encoding ``to``. Mirrors stylo's ``change.encoding``.

    ``from_encoding`` sets the source encoding for every file; left ``None`` it is
    guessed per file (see :func:`check_encoding`). Unlike stylo, this never
    overwrites in place — ``out_dir`` is required and created if absent — and the
    file contents (including line breaks) are preserved rather than collapsed.
    Returns ``out_dir``.
    """
    files = sorted(glob.glob(os.path.join(corpus_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"no files matching {pattern!r} in {corpus_dir!r}")
    if os.path.abspath(out_dir) == os.path.abspath(corpus_dir):
        raise ValueError("out_dir must differ from corpus_dir (no in-place overwrite)")
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        with open(path, "rb") as fh:
            raw = fh.read()
        enc = from_encoding or _guess_encoding(raw)
        text = raw.decode(enc, errors=errors)
        # Write bytes directly so original line endings are preserved exactly
        # (text mode would re-translate newlines on top of the source's).
        with open(os.path.join(out_dir, os.path.basename(path)), "wb") as fh:
            fh.write(text.encode(to, errors=errors))
    return out_dir
