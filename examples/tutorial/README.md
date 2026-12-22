# Tutorial corpus: a multi-label public-domain literary corpus

A corpus built for the pystylo stylometry tutorial. Its point is that **the
category you classify on is just a column you choose** (author, genre, period,
gender, nationality), so the same pipeline answers very different questions. The
corpus is designed so that you can see when an apparent signal is real and when
it is really a confound.

- **343 novels, ~37.9M word tokens**, all public domain, from Project Gutenberg.
- Every text is labelled in [`metadata.csv`](metadata.csv).
- Rebuilt reproducibly with [`build_corpus.py`](build_corpus.py).
- Learnability of every label is checked by [`validate_corpus.py`](validate_corpus.py).

## The notebooks

The tutorial is three notebooks, written for a reader new to stylometry, each
runnable on Google Colab or locally.

1. [`01_from_words_to_numbers.ipynb`](01_from_words_to_numbers.ipynb): turning a
   single sentence into word frequencies by hand, up to a small feature table.
2. [`02_measuring_style.ipynb`](02_measuring_style.ipynb): the whole corpus,
   distances, trees and a scatter, and which words mark authors versus genres.
3. [`03_classifying_categories.ipynb`](03_classifying_categories.ipynb):
   predicting any label from style, with a baseline and author-grouped
   cross-validation, the genre control, confounding, and an assignment.

## Columns

| column | values |
|---|---|
| `author` | person-unique key, e.g. `BronteCharlotte`, used for grouping |
| `title` | work title (for reference) |
| `genre` | `realist` (focal), `gothic`, `adventure`, `children`, `historical` |
| `period` | `early19` (1800-1840), `victorian` (1841-1885), `late` (1886-1920) |
| `gender` | `F`, `M` (author's documented gender, a simplification worth discussing) |
| `nat` | `BR`, `US` (recorded for confound-checking, not as a headline axis) |
| `slug` | filename stem in `corpus/` |
| `tokens` | token count under pystylo's `English.all` tokenizer |
| `source` | `pin` (hand-chosen title) or `extra` (an extra work by a pinned author) |

## Coverage

Authors per genre: realist 39, adventure 16, children 14, gothic 14, historical 14.
Of 86 authors, **83 have two or more works**, so authorship generalises across
books rather than across chunks of one book.

The corpus is built in two passes. A hand-chosen list of titles fixes the shape
(the genre, period, gender and nationality cells the lessons need), and then a
second pass pulls up to three further novels from each author who sits in a
single genre, to deepen every cell and give authorship plenty of material. Works
that turned out not to be novels (plays, verse, essays, and multi-author
anthologies mis-attributed to one writer) are excluded by id in `build_corpus.py`.

The **focal realist genre** is balanced on gender and reasonably spread on
period, so gender and period can be read with the other axes held in check:

```
realist  period x gender        realist  period x nationality
          F   M                           BR  US
early19  16  11                 early19   25   2
victorian 42  26                victorian 55  13
late     27  32                 late      22  37
```

The **contrast genres are deliberately imbalanced**. Historical (3 F / 31 M) and
adventure (16 F / 40 M, late-skewed) are the "you cannot ask about gender here"
demonstrators. That imbalance is the teaching point, not a defect.

## What the tests show

`validate_corpus.py` runs each label through author-grouped cross-validation (a
linear SVM), sweeping the number of most-frequent words, and reports accuracy
against the majority-class baseline. The results the notebooks rely on:

| label | baseline | 100 words | 1000 words | reading |
|---|---|---|---|---|
| authorship (83 authors) | 0.01 | 0.84 | 0.90 | strong, the payoff |
| period | 0.50 | 0.58 | 0.80 | strong |
| genre | 0.45 | 0.45 | 0.59 | null on function words, modest with content words |
| nationality | 0.66 | 0.66 | 0.86 | null on function words, strong with content words |
| gender (all) | 0.58 | 0.65 | 0.84 | looks strong before controls |
| gender within realist | 0.55 | 0.62 | 0.82 | still present with genre held |
| gender within realist + victorian | 0.62 | 0.57 | 0.69 | weak once genre and period held |
| gender within historical | 0.91 | 0.91 | 0.88 | pure imbalance, nothing learned |

The nulls are the ones we would predict. Genre and nationality sit on the
baseline at 100 words because those first words are almost all function words,
which carry style and not subject. Gender within historical fiction only matches
its baseline because nearly every historical book here is by a man, so guessing
"male" scores 0.91 on its own. Gender within a single genre and period is weak
but above baseline once the cell is large enough, which shows that most of the
apparent gender signal on the whole corpus was genre, period and nationality.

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

## Provenance and licensing

All texts are **public-domain works** downloaded from
[Project Gutenberg](https://www.gutenberg.org) and stripped of the Project
Gutenberg boilerplate header and footer for analysis. The underlying works are
out of copyright. The "Project Gutenberg" trademark applies to the original
packaged files, not to the public-domain text itself. The metadata labels
(`genre`, `period`, `gender`, `nat`) were assigned by hand for this tutorial.

To rebuild from scratch (re-downloads from Gutenberg) and re-check the labels:

```bash
python build_corpus.py
python validate_corpus.py
```
