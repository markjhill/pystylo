# Stylometry, part 3: classifying texts by any category

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb)

!!! note "Run it yourself"
    This page is a rendered copy of a notebook. Open it in [Google Colab](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb) to run every cell, or get the [notebook](https://github.com/markjhill/pystylo/blob/main/examples/tutorial/03_classifying_categories.ipynb) from the repository.


Authorship attribution is the famous use of stylometry, but it is only one case
of a more general move. We represent texts as word-frequency vectors, and then
ask whether some label a text carries can be predicted from those numbers. The
label can be the author. It can equally be the period, the genre, the author's
gender, or a national tradition. The machinery does not change when the label
changes.

That generality is the opportunity and the trap. The same method that
confidently identifies an author will also hand back a confident-looking number
for a label that it cannot really detect, or for one that is standing in for
something else. So this notebook is as much about honesty as about prediction:
how to tell a real result from one that only looks real.

**How to use this notebook.** Run the setup cell first, then the cells in order.
The final section sets out an assignment that uses everything here.


```python
# Setup. This runs on Google Colab and locally inside the pystylo repository.
import os, sys, subprocess

def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

try:
    import pystylo
except ImportError:
    _pip("git+https://github.com/markjhill/pystylo.git")
    import pystylo

def tutorial_dir():
    """Return the folder that holds metadata.csv and corpus/."""
    for base in (".", "examples/tutorial"):
        if os.path.isfile(os.path.join(base, "metadata.csv")):
            return base
    # On Colab there is no local copy, so fetch the repository once.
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

meta = pd.read_csv(os.path.join(TUT, "metadata.csv"))

def load_texts(rows):
    """Read the plain text of each row in a metadata table into a dict."""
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



## 1. One feature table for everything

We build the word-frequency table once and reuse it for every label. We keep up
to 1000 of the most frequent words, so that we can later vary how many we use.


```python
import numpy as np

corpus = pystylo.corpus_from_texts(load_texts(meta))
features = pystylo.rank_features(corpus)[:1000]            # the 1000 most frequent words
table = pystylo.table_for_features(corpus, features)       # relative frequencies
table = table.loc[meta.slug]                               # line rows up with meta
X = table.values
print("feature matrix:", X.shape, "(books, words)")
```

    feature matrix: (343, 1000) (books, words)
    

## 2. A classifier, and two tools for honesty

The classifier itself is short. We standardise the features so no single common
word dominates, then fit a linear support vector machine, which looks for the
combination of word rates that best separates the labelled groups.

Two habits turn this from a demo into an honest test, and we set them up before
looking at any result.

**A baseline.** A number means nothing on its own. If 70 percent of the books
are British, a classifier that simply says "British" every time scores 0.70. So
we always compare accuracy to the majority-class baseline: the score you get for
free by guessing the commonest label.

**Grouped cross-validation.** We never test on a book whose author also appears
in the training data. If we did, the classifier could recognise the author and
answer from that, and we would be measuring memorised authors rather than the
label we asked about. `LeaveOneGroupOut` with the author as the group holds every
one of an author's books out together. This is the single most important
precaution in the whole series.


```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score

def evaluate(mask, y, groups, n_features=500):
    """Accuracy and majority baseline for predicting y, grouped by `groups`."""
    idx = np.where(np.asarray(mask))[0]
    Xs = X[idx][:, :n_features]
    ys = np.asarray(y)[idx]
    gs = np.asarray(groups)[idx]
    clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))
    pred = cross_val_predict(clf, Xs, ys, groups=gs, cv=LeaveOneGroupOut())
    acc = accuracy_score(ys, pred)
    baseline = pd.Series(ys).value_counts(normalize=True).max()
    return acc, baseline, len(idx)

everything = np.ones(len(meta), dtype=bool)
```

## 3. The payoff: authorship

We start with the label the method is built for. We keep authors who have at
least two books, group by book so that each book is tested against the others,
and ask the classifier to name the author. With 83 authors in play, guessing
would score about one percent.


```python
rep = meta.author.value_counts()
multi = meta[meta.author.isin(rep[rep >= 2].index)]
idx = multi.index.values
clf = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))
pred = cross_val_predict(clf, X[idx][:, :500], multi.author.values,
                         groups=multi.slug.values, cv=LeaveOneGroupOut())
acc = accuracy_score(multi.author.values, pred)
print(f"authors: {multi.author.nunique()}   chance: {1/multi.author.nunique():.2f}"
      f"   accuracy: {acc:.2f}")
```

    authors: 83   chance: 0.01   accuracy: 0.91
    

Around 0.9 against a chance of 0.01. This is what a strong, real signal looks
like: the style of a book points clearly at its author even when the classifier
has never seen that book before. Everything that follows is measured against
this standard.

## 4. A second label: period

Now we change the label and keep everything else the same. Can the writing tell
us roughly when a book was written? We group by author, so the classifier has to
generalise across writers rather than memorise them.


```python
acc, base, n = evaluate(everything, meta.period, meta.author, n_features=500)
print(f"period   n={n}   baseline={base:.2f}   accuracy={acc:.2f}")
```

    period   n=343   baseline=0.50   accuracy=0.71
    

Clearly above baseline. Period leaves a real trace in common-word usage, though
a weaker one than authorship. The method transfers to a non-authorship label
without any change.

## 5. What the features are: genre and the number of words

Genre is the label people most expect style to capture, and it is the one that
teaches the most. Recall from part 2 that function words separate authors while
content words separate genres. If that is right, then a classifier given only a
handful of the most frequent words, which are almost all function words, should
be close to useless for genre, and should improve only as we let in enough words
to reach content. We can test that directly by sweeping the number of words.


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
    

At 100 words the classifier sits essentially on the baseline: function words
carry almost no information about genre. As we add words, and so reach
content-bearing vocabulary, genre becomes modestly predictable. This is not a
failure, it is the lesson. The accuracy you get depends on which features you
chose, and you cannot read a result without knowing what went into it. A genre
result at 100 words and the same result at 1000 words mean different things.

## 6. The hard part: confounding

Here is the trap in full. Consider the author's gender. On the whole corpus it
looks quite predictable.


```python
acc, base, n = evaluate(everything, meta.gender, meta.author, n_features=500)
print(f"gender, whole corpus   n={n}   baseline={base:.2f}   accuracy={acc:.2f}")
```

    gender, whole corpus   n=343   baseline=0.58   accuracy=0.77
    

That looks like a real signal. But the literary record entangles gender with
other things. In this corpus, as in the archive it is drawn from, gender is
correlated with genre, with period and with national tradition. A classifier
asked about gender can score well by picking up on any of those instead. The
only way to find out whether style carries gender as such is to hold the
confounds fixed and look again.

We do that in stages: first within a single genre, then within a single genre
and period together.


```python
realist = (meta.genre == "realist").values
vic = realist & (meta.period == "victorian").values

for label, mask in [("gender, whole corpus", everything),
                    ("gender within realist", realist),
                    ("gender within realist + victorian", vic)]:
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
cell holds enough authors to measure. An earlier, smaller version of this cell
had too few writers to say anything, which is its own warning about reading a
weak result from thin data.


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
    

The accuracy looks high, but it is equal to the baseline, because almost every
historical book is by a man and guessing "male" every time scores just as well.
The classifier has learned nothing about gender. Without the baseline beside it,
that number would be badly misleading. A high score in an imbalanced group is
the most common way to fool yourself in this kind of work.

## 8. Your assignment

You now have every tool you need: a way to turn texts into numbers, a classifier,
a baseline, and grouped cross-validation. The task is to use them honestly.

1. **Choose a question.** Pick one label column from the corpus (`period`,
   `genre`, `gender` or `nat`), or define a grouping of your own from the
   metadata. State as a sentence what you expect to find and why.
2. **Predict it.** Build the feature table, choose how many words to use, and run
   `evaluate` grouped by author. Always report the baseline next to the accuracy.
3. **Control for genre.** Repeat the test inside a single genre, and if you can
   inside a single genre and period. Genre is the first confound to rule out,
   because otherwise any result can be dismissed as "that is just genre".
4. **Vary the number of words** and say how the result changes. A result that
   only appears at 1000 words is about content; one already present at 100 words
   is about style.
5. **Write up what you found, including nulls.** A label that turns out not to be
   predictable once confounds are controlled, or whose accuracy only matches its
   baseline, is a real and reportable finding. Say which it is, and why.

The mark is not for a high accuracy. It is for a test that could have failed, run
carefully, and read honestly.
