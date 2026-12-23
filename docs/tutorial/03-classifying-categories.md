# Stylometry, part 3: classifying texts by any category

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb)

!!! note "Run it yourself"
    This page is a rendered copy of a notebook. Open it in [Google Colab](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb) to run every cell, or get the [notebook](https://github.com/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb) from the repository.


Authorship attribution is the famous use of stylometry, but it is one case of a
more general procedure. We represent texts as word-frequency vectors, and then
ask whether some label a text carries can be predicted from those numbers. The
label can be the author. It can equally be the period, the genre, the author's
gender, or a national tradition. The machinery does not change when the label
changes.

That generality is both the opportunity and the trap. The same method that
confidently identifies an author will also hand back a confident-looking number
for a label it cannot really detect, or for one that is standing in for something
else. So this notebook is as much about honesty as about prediction: how to tell
a real result from one that only looks real.

**How to use this notebook.** Run the setup cell first, then the cells in order.


```python
# Setup. This cell runs on Google Colab and locally inside the pystylo repository.
import os, sys, subprocess

def _pip(*pkgs):
    """Install packages quietly (needed on a fresh Colab runtime)."""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

# Install pystylo if it is not already importable.
try:
    import pystylo
except ImportError:
    _pip("git+https://github.com/markjhill/pystylo.git")
    import pystylo

def tutorial_dir():
    """Return the folder that holds metadata.csv and the corpus/ directory.

    Locally that folder is already next to this notebook. On Colab there is no
    local copy, so we download the repository once and point at the copy inside it.
    """
    for base in (".", "examples/tutorial"):
        if os.path.isfile(os.path.join(base, "metadata.csv")):
            return base
    import tarfile, urllib.request
    root = "pystylo_repo"
    if not os.path.isdir(root):
        print("Downloading the tutorial corpus from GitHub (about 35 MB) ...")
        tgz, _ = urllib.request.urlretrieve(
            "https://github.com/markjhill/pystylo/archive/refs/heads/main.tar.gz")
        with tarfile.open(tgz) as t:
            t.extractall(root)
    return os.path.join(root, "pystylo-main", "examples", "tutorial")

TUT = tutorial_dir()
print("corpus folder:", TUT)
```

    corpus folder: .
    


```python
import gzip
import pandas as pd

# metadata.csv has one row per book, with its labels (author, genre, period, ...).
meta = pd.read_csv(os.path.join(TUT, "metadata.csv"))

def load_texts(rows):
    """Read the plain text of each book in a metadata table into a dict.

    The key is the book's slug (its filename stem); the value is the full text.
    """
    out = {}
    for _, r in rows.iterrows():
        path = os.path.join(TUT, "corpus", r.slug + ".txt.gz")
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            out[r.slug] = fh.read()
    return out

print(len(meta), "books,", f"{meta.tokens.sum():,}", "word tokens in total")
meta.head()
```

    343 books, 37,921,302 word tokens in total
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>id</th>
      <th>author</th>
      <th>title</th>
      <th>genre</th>
      <th>period</th>
      <th>gender</th>
      <th>nat</th>
      <th>slug</th>
      <th>tokens</th>
      <th>source</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>940</td>
      <td>CooperJamesFenimore</td>
      <td>Last of the Mohicans</td>
      <td>adventure</td>
      <td>early19</td>
      <td>M</td>
      <td>US</td>
      <td>CooperJamesFenimore_adventure_940</td>
      <td>148876</td>
      <td>pin</td>
    </tr>
    <tr>
      <th>1</th>
      <td>3285</td>
      <td>CooperJamesFenimore</td>
      <td>The Deerslayer</td>
      <td>adventure</td>
      <td>early19</td>
      <td>M</td>
      <td>US</td>
      <td>CooperJamesFenimore_adventure_3285</td>
      <td>213444</td>
      <td>pin</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1880</td>
      <td>CooperJamesFenimore</td>
      <td>The Pathfinder; Or, The Inland Sea</td>
      <td>adventure</td>
      <td>early19</td>
      <td>M</td>
      <td>US</td>
      <td>CooperJamesFenimore_adventure_1880</td>
      <td>177926</td>
      <td>extra</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2275</td>
      <td>CooperJamesFenimore</td>
      <td>The Pioneers; Or, The Sources of the Susquehanna</td>
      <td>adventure</td>
      <td>early19</td>
      <td>M</td>
      <td>US</td>
      <td>CooperJamesFenimore_adventure_2275</td>
      <td>172492</td>
      <td>extra</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2282</td>
      <td>CooperJamesFenimore</td>
      <td>Tales for Fifteen; Or, Imagination and Heart</td>
      <td>adventure</td>
      <td>early19</td>
      <td>M</td>
      <td>US</td>
      <td>CooperJamesFenimore_adventure_2282</td>
      <td>40677</td>
      <td>extra</td>
    </tr>
  </tbody>
</table>
</div>



## 1. One feature table for every question

We build the word-frequency table once and reuse it for every label. We keep up
to 1000 of the most frequent words, so that later we can vary how many we use and
watch the result change. `rank_features` returns the words ordered by overall
frequency, and `table_for_features` gives their relative frequency in each book.


```python
import numpy as np

corpus = pystylo.corpus_from_texts(load_texts(meta))
features = pystylo.rank_features(corpus)[:1000]        # the 1000 most frequent words
table = pystylo.table_for_features(corpus, features)   # relative frequencies, one row per book
table = table.loc[meta.slug]                           # put the rows in the same order as meta
X = table.values                                       # the feature matrix: books x words
print("feature matrix:", X.shape, "(books, words)")
```

    feature matrix: (343, 1000) (books, words)
    

## 2. Setting up an honest test

Our classifier has two parts, and before we run it on anything we add two
precautions that turn a demonstration into a test that could actually fail.

**The classifier.** We standardise the features, so that no single common word
dominates simply because it is frequent, and then fit a linear support vector
machine. A support vector machine looks for the boundary that best separates the
labelled groups; the linear version weights the word rates and adds them up,
which is a sensible default for this kind of data and is easy to reason about.

**Precaution one, a baseline.** An accuracy figure means nothing on its own. If
70 per cent of the books are British, then always guessing "British" scores 0.70
without learning anything. So we always compare accuracy to the majority-class
baseline: the score you get for free by guessing the commonest label. A result
only counts if it clears that bar.

**Precaution two, grouped cross-validation.** We never test on a book whose
author also appears in the training data. Here is why it matters. Suppose we are
predicting period, and the training set contains three Dickens novels from the
1850s. If a fourth Dickens novel is in the test set, the classifier can recognise
Dickens from his style and infer the period from that, without learning anything
general about the 1850s. We would be measuring memorised authors, not period.
`LeaveOneGroupOut` with the author as the group holds all of an author's books
out together, so the classifier must generalise across writers. This is the
single most important precaution in the whole series.

The next cell builds the classifier and a small helper that applies both
precautions. Read the comments: this function is used for every result below.


```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score

def evaluate(mask, y, groups, n_features=500):
    """Measure how well a label can be predicted from style, done honestly.

    Parameters
    ----------
    mask : boolean array over all books
        Which books to include (lets us restrict to, say, realist novels only).
    y : the label we are trying to predict, one value per book (e.g. meta.period).
    groups : the grouping used to keep training and test separate (e.g. meta.author),
        so no author appears in both.
    n_features : how many of the most frequent words to use.

    Returns
    -------
    (accuracy, baseline, n) : the cross-validated accuracy, the majority-class
        baseline to compare it against, and the number of books used.
    """
    idx = np.where(np.asarray(mask))[0]        # positions of the included books
    Xs = X[idx][:, :n_features]                # their features, first n_features words
    ys = np.asarray(y)[idx]                     # their labels
    gs = np.asarray(groups)[idx]               # their groups (authors)

    # Standardise, then a linear SVM, wrapped so scaling is refit inside each fold.
    clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))

    # Predict each book while it, and every book by its author, is held out.
    pred = cross_val_predict(clf, Xs, ys, groups=gs, cv=LeaveOneGroupOut())

    acc = accuracy_score(ys, pred)
    baseline = pd.Series(ys).value_counts(normalize=True).max()   # always-guess-commonest
    return acc, baseline, len(idx)

# A mask that selects every book, for the whole-corpus tests.
everything = np.ones(len(meta), dtype=bool)
print("ready")
```

    ready
    

## 3. Authorship

We start with the label the method was built for. We keep the authors who have at
least two books, so that there is always another book by the same author to learn
from, and we group by book, meaning each book in turn is identified from the
others. With 83 authors in play, blind guessing would score about one in a
hundred.


```python
# Authors with two or more works, so each book can be matched to its siblings.
rep = meta.author.value_counts()
multi = meta[meta.author.isin(rep[rep >= 2].index)]
idx = multi.index.values

clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))
# Group by slug: every book is its own test case, trained on all the others.
pred = cross_val_predict(clf, X[idx][:, :500], multi.author.values,
                         groups=multi.slug.values, cv=LeaveOneGroupOut())
acc = accuracy_score(multi.author.values, pred)
print(f"authors: {multi.author.nunique()}   chance: {1 / multi.author.nunique():.2f}"
      f"   accuracy: {acc:.2f}")
```

    authors: 83   chance: 0.01   accuracy: 0.91
    

Around 0.9 against a chance of 0.01. This is what a strong, real signal looks
like: the style of a book points clearly at its author even when the classifier
has never seen that book before. Everything that follows is measured against this
standard. For the wider state of the art in authorship attribution, see
Stamatatos (2009).

## 4. A second label: period

Now we change the label and keep everything else the same. Can the writing tell
us roughly when a book was written? We group by author, so the classifier has to
generalise across writers rather than lean on any one of them.


```python
acc, base, n = evaluate(everything, meta.period, meta.author, n_features=500)
print(f"period   n={n}   baseline={base:.2f}   accuracy={acc:.2f}")
```

    period   n=343   baseline=0.50   accuracy=0.71
    

Clearly above baseline. Period leaves a real trace in common-word usage, a
weaker one than authorship but unmistakable. The method has transferred to a
non-authorship label with no change at all, which is the general point of the
notebook: the same pipeline answers a different question.

## 5. Genre and the number of words

Genre is the label people most expect style to capture, and it teaches the most.
Recall from part 2 that function words separate authors while content words
separate genres. If that is right, then a classifier given only a handful of the
most frequent words, which are almost all function words, should be close to
useless for genre, and should improve only as we allow in enough words to reach
content. We can test that directly by sweeping the number of words.


```python
print("predicting genre, grouped by author:")
for nf in [100, 300, 1000]:
    acc, base, n = evaluate(everything, meta.genre, meta.author, n_features=nf)
    print(f"  {nf:4d} words   baseline={base:.2f}   accuracy={acc:.2f}")
```

    predicting genre, grouped by author:
    

       100 words   baseline=0.45   accuracy=0.45
    

       300 words   baseline=0.45   accuracy=0.55
    

      1000 words   baseline=0.45   accuracy=0.59
    

At 100 words the classifier sits essentially on the baseline: the function words
that identify an author so well carry almost no information about genre. As we
add words, and so reach content-bearing vocabulary, genre becomes modestly
predictable, but it never approaches the accuracy we saw for authorship.

This is not a failure, it is the lesson, and it has a practical edge. The
accuracy you report depends on which features you chose, so a result cannot be
read without stating what went into it. A genre result at 100 words and the same
result at 1000 words are answers to different questions: one asks whether genre
lives in grammatical habit, the other whether it lives in subject matter. Here
the answer is clear, it lives in subject matter.

## 6. Confounding: when a signal is really something else

Here is the trap in full. Consider the author's gender. Automatic gender
classification from text has a research literature of its own (Koppel, Argamon
and Shimoni 2002), and on the whole corpus it looks quite predictable.


```python
acc, base, n = evaluate(everything, meta.gender, meta.author, n_features=500)
print(f"gender, whole corpus   n={n}   baseline={base:.2f}   accuracy={acc:.2f}")
```

    gender, whole corpus   n=343   baseline=0.58   accuracy=0.77
    

That looks like a real signal. But we saw in part 2 that the labels in this
corpus, as in the archive it is drawn from, are entangled. Gender travels
alongside genre, period and national tradition. The crosstabs below show the
problem directly, within realist fiction alone.


```python
realist = meta[meta.genre == "realist"]
print("realist fiction, period against gender:")
print(pd.crosstab(realist.period, realist.gender), "\n")
print("realist fiction, national tradition against gender:")
print(pd.crosstab(realist.nat, realist.gender))
```

    realist fiction, period against gender:
    gender      F   M
    period           
    early19    16  11
    late       27  32
    victorian  42  26 
    
    realist fiction, national tradition against gender:
    gender   F   M
    nat           
    BR      51  51
    US      34  18
    

Gender is not evenly spread even inside one genre: the periods and the national
traditions lean differently for women and men. So a classifier asked about
gender can score well by detecting any of those instead. The only way to find out
whether style carries gender as such is to hold the other labels fixed and look
again. We do that in two stages: first within a single genre, then within a
single genre and period together.


```python
vic = (meta.genre == "realist") & (meta.period == "victorian")

tests = [("gender, whole corpus", everything),
         ("gender within realist", (meta.genre == "realist").values),
         ("gender within realist + victorian", vic.values)]
for label, mask in tests:
    acc, base, n = evaluate(mask, meta.gender, meta.author, n_features=500)
    print(f"{label:38} n={n:3d}  baseline={base:.2f}  accuracy={acc:.2f}")
```

    gender, whole corpus                   n=343  baseline=0.58  accuracy=0.77
    gender within realist                  n=154  baseline=0.55  accuracy=0.78
    gender within realist + victorian      n= 68  baseline=0.62  accuracy=0.69
    

Watch what each control actually does. Holding genre fixed barely changes the
result: gender is still predicted at about 0.78 inside realist fiction, because
within that one genre gender is still tangled with period and with national
tradition. Only when we also hold the period fixed, in the realist and Victorian
cell, does accuracy fall to about 0.69 against a baseline of 0.62, a little above
chance and far below what we saw for authorship or period.

The lesson has two parts. Most of what looked like a gender signal on the whole
corpus was really genre, period and nationality showing through, and controlling
a single one of them was not enough to reveal that. The faint effect that
survives both controls is small, and it only appears at all once the controlled
group holds enough authors to measure. An earlier, smaller version of this group
had too few writers to say anything, which is its own warning about reading a
weak result from thin data.

## 7. When a high number means nothing

One more case shows why the baseline earns its place beside every result.
Historical fiction in this corpus is written overwhelmingly by men. Watch the
accuracy and the baseline together.


```python
hist = (meta.genre == "historical").values
acc, base, n = evaluate(hist, meta.gender, meta.author, n_features=500)
print(f"gender within historical   n={n}   baseline={base:.2f}   accuracy={acc:.2f}")
print("\nbooks by gender in historical fiction:")
print(meta[hist].gender.value_counts())
```

    gender within historical   n=34   baseline=0.91   accuracy=0.91
    
    books by gender in historical fiction:
    gender
    M    31
    F     3
    Name: count, dtype: int64
    

The accuracy looks high, but it equals the baseline, because almost every
historical book is by a man and guessing "male" every time scores just as well.
The classifier has learned nothing about gender. Without the baseline beside it,
that number would be badly misleading. A high score in an imbalanced group is the
commonest way to fool yourself in this kind of work.

## 8. What this shows

It helps to put the results side by side.


```python
import matplotlib.pyplot as plt

# Collect each result as (label, accuracy, baseline) at 500 words.
results = []
results.append(("authorship", acc_auth := accuracy_score(
    multi.author.values,
    cross_val_predict(make_pipeline(StandardScaler(), SVC(kernel="linear", C=1)),
                      X[idx][:, :500], multi.author.values,
                      groups=multi.slug.values, cv=LeaveOneGroupOut())),
    1 / multi.author.nunique()))
for label, mask, y in [("period", everything, meta.period),
                       ("genre", everything, meta.genre),
                       ("gender (all)", everything, meta.gender),
                       ("gender | realist", (meta.genre == "realist").values, meta.gender),
                       ("gender | realist+vic", vic.values, meta.gender),
                       ("gender | historical", hist, meta.gender)]:
    a, b, _ = evaluate(mask, y, meta.author, n_features=500)
    results.append((label, a, b))

labels = [r[0] for r in results]
accs = [r[1] for r in results]
bases = [r[2] for r in results]

y = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(y, accs, color="#2166ac", label="accuracy")
ax.plot(bases, y, "o", color="#b2182b", label="baseline")   # baseline marker per row
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel("cross-validated accuracy (bar) and baseline (dot), 500 words")
ax.set_xlim(0, 1)
ax.legend(loc="lower right")
ax.set_title("A label is only detectable when its bar clears its dot")
plt.tight_layout()
plt.show()
```


    
![png](03-classifying-categories_files/03-classifying-categories_22_0.png)
    


The chart tells the whole story at a glance. Authorship and period clear their
baselines by a wide margin. Genre clears its baseline only modestly, and only
because we used enough words to reach content. Gender clears it on the whole
corpus and inside realist fiction, but once genre and period are both controlled
the bar nearly meets the dot, and inside historical fiction it sits right on the
dot and means nothing.

The method is the same every time. What changes is whether the question can be
answered honestly, and the baseline and the controls are what let us tell. A
result that clears its baseline after the confounds are held fixed is worth
reporting. So is a result that does not, because a label which cannot be
recovered once genre and period are controlled is a genuine finding about style,
not a dead end.

## References

- Stamatatos, E. (2009). "A Survey of Modern Authorship Attribution Methods". *Journal of the American Society for Information Science and Technology* 60(3), 538-556. <https://doi.org/10.1002/asi.21001>
- Koppel, M., Argamon, S. and Shimoni, A. R. (2002). "Automatically Categorizing Written Texts by Author Gender". *Literary and Linguistic Computing* 17(4), 401-412. <https://doi.org/10.1093/llc/17.4.401>
- Burrows, J. (2002). "'Delta': a Measure of Stylistic Difference and a Guide to Likely Authorship". *Literary and Linguistic Computing* 17(3), 267-287. <https://doi.org/10.1093/llc/17.3.267>
- Evert, S., Proisl, T., Jannidis, F., Reger, I., Pielstroem, S., Schoech, C. and Vitt, T. (2017). "Understanding and explaining Delta measures for authorship attribution". *Digital Scholarship in the Humanities* 32(suppl 2), ii4-ii16. <https://doi.org/10.1093/llc/fqx023>
- Eder, M., Rybicki, J. and Kestemont, M. (2016). "Stylometry with R: A Package for Computational Text Analysis". *The R Journal* 8(1), 107-121. <https://journal.r-project.org/archive/2016/RJ-2016-007/index.html>
