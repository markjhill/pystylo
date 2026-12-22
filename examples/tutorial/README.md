# Tutorial corpus: a multi-label public-domain literary corpus

A corpus built for the pystylo stylometry tutorial. Its point is that **the
category you classify on is just a column you choose** — author, genre, period,
gender, nationality — so the same pipeline answers very different questions, and
the corpus is designed to let you *see* when an apparent signal is really a
confound.

- **130 novels, ~16.1M tokens**, all public domain, from Project Gutenberg.
- Every text is labelled on five columns in [`metadata.csv`](metadata.csv):
  `author`, `genre`, `period`, `gender` (of the author), `nat` (nationality).
- Rebuilt reproducibly with [`build_corpus.py`](build_corpus.py).

## Columns

| column | values |
|---|---|
| `genre` | `realist` (focal), `gothic`, `adventure`, `children`, `historical` |
| `period` | `early19` (1800–1840), `victorian` (1841–1885), `late` (1886–1920) |
| `gender` | `F`, `M` (author's documented gender — a simplification worth discussing) |
| `nat` | `BR`, `US`, `CA` (recorded for confound-checking, not as a headline axis) |
| `tokens` | token count under pystylo's `English.all` tokenizer |

## Coverage (what the archive actually gives us)

Authors per genre: realist 29, adventure 15, gothic 14, children 14, historical 14.
**37 authors have two or more works**, so authorship generalises across books, not
just across chunks of one book.

The **focal realist genre** is deliberately balanced, so gender and period can be
read with the other axes held in check:

```
realist  period × gender        realist  period × nationality
          F   M                            BR  US
early19   8   3                 early19    10   1
victorian 11  7                 victorian  14   4
late      9   12                late        8  13
```

The **contrast genres are deliberately imbalanced** — adventure (4 F / 18 M,
late-skewed) and historical (3 F / 13 M) are the "you *can't* ask about gender or
period here" demonstrators. That imbalance is the teaching point, not a defect.

### Known gaps (archive facts, to be taught not hidden)

- **Early-19C male realist is thin** (3 authors) and **early-19C American realist
  barely exists** — the domestic novel of 1800–1840 is overwhelmingly female and
  British.
- **No early-19C children's fiction** — children's fiction as a genre is a later
  invention.
- Nationality skews British overall; it is recorded to *check* confounds (e.g. "is
  this period effect really British-vs-American?"), not to classify on directly.

## Using it

```python
import gzip, pandas as pd, pystylo

meta = pd.read_csv("metadata.csv")
texts = {}
for _, r in meta.iterrows():
    with gzip.open(f"corpus/{r.slug}.txt.gz", "rt", encoding="utf-8") as fh:
        texts[r.slug] = fh.read()

# classify on ANY column: swap `genre` for `period`, `gender`, ...
labels = dict(zip(meta.slug, meta.genre))
```

## Provenance & licensing

All texts are **public-domain works** downloaded from
[Project Gutenberg](https://www.gutenberg.org) and stripped of the Project
Gutenberg boilerplate header/footer for analysis. The underlying works are out of
copyright; the "Project Gutenberg" trademark applies to the original packaged
files, not to the public-domain text itself. The metadata labels (`genre`,
`period`, `gender`, `nat`) were assigned by hand for this tutorial. To rebuild from
scratch (re-downloads from Gutenberg):

```bash
python build_corpus.py
```
