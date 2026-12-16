#!/usr/bin/env python3
"""Download the Shakespeare and Marlowe plays for this showcase from Project
Gutenberg and strip the PG boilerplate, leaving the public-domain play text.

Run once:  python -I fetch_corpus.py
Downloads land in ./_raw (gitignored); cleaned texts go to ./corpus/{shakespeare,marlowe}.
"""
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "_raw")
CORPUS = os.path.join(HERE, "corpus")

# Gutenberg ebook IDs (standard public-domain editions).
PLAYS = {
    "shakespeare": {"Hamlet": 2265, "JuliusCaesar": 2263, "Macbeth": 2264},
    "marlowe": {"DoctorFaustus": 811, "EdwardII": 20288, "Tamburlaine": 1094},
}

START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                   re.IGNORECASE | re.DOTALL)
END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                 re.IGNORECASE | re.DOTALL)


def fetch(ebook_id: int) -> str:
    url = f"https://www.gutenberg.org/cache/epub/{ebook_id}/pg{ebook_id}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "pystylo-validation/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def strip_boilerplate(text: str) -> str:
    m1 = START.search(text)
    m2 = END.search(text)
    body = text[m1.end():m2.start()] if (m1 and m2) else text
    # Drop everything up to the first act/scene/prologue (title page, transcriber
    # credit, contents) so only the play itself remains.
    body = re.sub(r"\A.*?(?=\n\s*(?:ACT|SCENE|Actus|THE PROLOGUE|PROLOGUE)\b)",
                  "", body, count=1, flags=re.IGNORECASE | re.DOTALL)
    # Remove editorial apparatus from the scholarly (Dyce) editions: footnote
    # blocks, footnote reference markers, and any stray transcriber credit.
    body = re.sub(r"\[Footnote[^\]]*\]", "", body, flags=re.IGNORECASE | re.DOTALL)
    body = re.sub(r"\[\d+\]", "", body)
    body = re.sub(r"^\s*Produced by .*$", "", body, flags=re.IGNORECASE | re.MULTILINE)
    return body.strip()


def main():
    os.makedirs(RAW, exist_ok=True)
    for group, plays in PLAYS.items():
        out_dir = os.path.join(CORPUS, group)
        os.makedirs(out_dir, exist_ok=True)
        for name, eid in plays.items():
            raw_path = os.path.join(RAW, f"pg{eid}.txt")
            if not os.path.exists(raw_path):
                print(f"  downloading {group}/{name} (#{eid}) ...")
                with open(raw_path, "w", encoding="utf-8") as fh:
                    fh.write(fetch(eid))
                time.sleep(1)
            raw = open(raw_path, encoding="utf-8").read()
            body = strip_boilerplate(raw)
            with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as fh:
                fh.write(body)
            print(f"  {group}/{name}: {len(body.split()):,} whitespace-words")


if __name__ == "__main__":
    main()
