"""Split the Project Gutenberg Federalist Papers (pg18.txt) into per-paper files.

Authorship: the canonical sets are used for the disputed (49-58, 62, 63) and joint
(18, 19, 20) papers; sole-author papers take the byline printed under each `No.`
header. Run with -I.

Usage: python -I split_federalist.py <pg18.txt> <corpus_out_dir>
"""
import os
import re
import shutil
import sys

RAW, OUT = sys.argv[1], sys.argv[2]

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def roman_to_int(s):
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


BYLINES = {
    "HAMILTON": "Hamilton",
    "MADISON": "Madison",
    "JAY": "Jay",
    "HAMILTON OR MADISON": "disputed",
    "HAMILTON AND MADISON": "joint",
}
DISPUTED = set(range(49, 59)) | {62, 63}   # 49-58, 62, 63  (12 papers)
JOINT = {18, 19, 20}

with open(RAW, encoding="utf-8") as fh:
    text = fh.read()

start = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
end = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK", text)
body = text[start.end() if start else 0 : end.start() if end else len(text)]

header = re.compile(r"(?m)^No\.\s+([IVXLCDM]+)\.\s*$")
matches = list(header.finditer(body))

papers = {}   # num -> (byline_author, body_text)
for i, m in enumerate(matches):
    num = roman_to_int(m.group(1))
    chunk = body[m.end() : matches[i + 1].start() if i + 1 < len(matches) else len(body)]
    lines = chunk.splitlines()
    author = idx = None
    for j, ln in enumerate(lines[:15]):
        if ln.strip() in BYLINES:
            author, idx = BYLINES[ln.strip()], j
            break
    if author is None:
        continue
    paper = re.sub(r"\s*PUBLIUS\.\s*$", "", "\n".join(lines[idx + 1:]).strip()).strip()
    if len(paper) < 500:
        continue
    if num in papers:  # duplicate header for same number: keep the longer text
        print(f"  note: duplicate header for No. {num}; keeping longer body")
        if len(paper) <= len(papers[num][1]):
            continue
    papers[num] = (author, paper)

dirs = {"train": os.path.join(OUT, "train"), "test": os.path.join(OUT, "test"),
        "joint": os.path.join(OUT, "joint")}
for d in dirs.values():
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):  # clear stale files without removing the dir
        if f.endswith(".txt"):
            os.remove(os.path.join(d, f))

counts = {}
for num, (author, paper) in sorted(papers.items()):
    if num in DISPUTED:
        label, folder = "disputed", "test"
    elif num in JOINT:
        label, folder = "joint", "joint"
    else:
        label, folder = author, "train"
    with open(os.path.join(dirs[folder], f"{label}_{num:02d}.txt"), "w", encoding="utf-8") as out:
        out.write(paper + "\n")
    counts[label] = counts.get(label, 0) + 1

print("papers:", dict(sorted(counts.items())), "total", sum(counts.values()))
assert counts == {"Hamilton": 51, "Madison": 14, "Jay": 5, "disputed": 12, "joint": 3}, "unexpected counts"
print("OK: canonical Federalist split (Hamilton 51, Madison 14, Jay 5, disputed 12, joint 3)")
