# Stylometry, part 2: measuring and seeing style

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb)

!!! note "Run it yourself"
    This page is a rendered copy of a notebook. Open it in [Google Colab](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb) to run every cell, or get the [notebook](https://github.com/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb) from the repository.


In part 1 we turned a sentence into a row of word frequencies. Here we do the
same thing to a whole library and ask a new question: given several hundred
novels, which ones resemble each other in style, and what does that resemblance
track?

To answer it we need a collection of texts that carry labels we can test
against. The corpus used here is 343 public-domain novels from Project
Gutenberg. Every book is tagged with its author, its approximate period, a broad
genre, the author's gender, and a national tradition. That last point is the one
to keep in mind through the whole series: an author is only one of several
labels a text carries, and the method we build treats them all the same way.

**How to use this notebook.** Run the setup cell first. On Colab it installs
`pystylo` and downloads the corpus; locally it finds the corpus in the
repository. Then run the cells in order.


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



## 1. What is in the corpus

Each row of `meta` describes one book. The columns we will use are `author`,
`genre`, `period`, `gender` and `nat` (national tradition). Let us look at how
the books are spread across a couple of these labels.


```python
print("books per genre:")
print(meta.genre.value_counts(), "\n")
print("genre against period:")
pd.crosstab(meta.genre, meta.period)
```

    books per genre:
    genre
    realist       154
    adventure      56
    children       55
    gothic         44
    historical     34
    Name: count, dtype: int64 
    
    genre against period:
    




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
      <th>period</th>
      <th>early19</th>
      <th>late</th>
      <th>victorian</th>
    </tr>
    <tr>
      <th>genre</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>adventure</th>
      <td>5</td>
      <td>49</td>
      <td>2</td>
    </tr>
    <tr>
      <th>children</th>
      <td>0</td>
      <td>41</td>
      <td>14</td>
    </tr>
    <tr>
      <th>gothic</th>
      <td>12</td>
      <td>12</td>
      <td>20</td>
    </tr>
    <tr>
      <th>historical</th>
      <td>7</td>
      <td>11</td>
      <td>16</td>
    </tr>
    <tr>
      <th>realist</th>
      <td>27</td>
      <td>59</td>
      <td>68</td>
    </tr>
  </tbody>
</table>
</div>



Two things are worth noticing already. The genres are not the same size, and
they are not evenly spread across periods: adventure writing here is mostly
late, for example. Uneven labels like these are not a flaw in the data, they are
a feature of the literary record, and learning to see them is part of the point.
We return to the consequences in part 3.

## 2. Build the feature table

We repeat the part 1 move for every book at once. `corpus_from_texts` tokenises
the texts, and `frequency_table` gives the relative frequency of every word in
every book. This step does the heavy tokenising, so it takes a little time.


```python
texts = load_texts(meta)
corpus = pystylo.corpus_from_texts(texts)
freqs = pystylo.frequency_table(corpus)     # relative frequencies, one row per book
print("shape (books, distinct words):", freqs.shape)
```

    shape (books, distinct words): (343, 179087)
    

That is a very wide table, one column per distinct word. We do not want all of
them. The convention in stylometry is to keep the most frequent words, which as
we saw are mostly function words. `select_mfw` keeps the top however-many. We
take the top 100 to start.


```python
mfw100 = pystylo.select_mfw(freqs, 100, 100)
print("kept", mfw100.shape[1], "most frequent words")
list(mfw100.columns[:20])
```

    kept 100 most frequent words
    




    ['the',
     'and',
     'to',
     'of',
     'a',
     'i',
     'in',
     'he',
     'was',
     'that',
     'it',
     'her',
     'you',
     'his',
     'had',
     'she',
     'with',
     'as',
     'for',
     'not']



As expected, the most frequent words across the whole corpus are function words.
These 100 numbers per book are the fingerprint we will work with.

## 3. How far apart are two texts

To compare fingerprints we need a measure of distance. A small distance means
two books use their common words in similar proportions. `pystylo` offers
several measures; we use Cosine Delta (named `wurzburg` here), a standard choice
for authorship work.


```python
dist = pystylo.distance_matrix(mfw100, "wurzburg")
print("distance matrix shape:", dist.shape)

# Take one book and list the five books closest to it in style.
example = meta[meta.author == "AustenJane"].iloc[0].slug
nearest = dist[example].sort_values().iloc[1:6]   # skip itself at distance 0
info = meta.set_index("slug")
for slug, d in nearest.items():
    print(f"{d:.3f}   {info.loc[slug, 'author']:18} {info.loc[slug, 'title'][:30]}")
```

    distance matrix shape: (343, 343)
    0.105   AustenJane         Sense and Sensibility
    0.132   AustenJane         Mansfield Park
    0.143   AustenJane         Northanger Abbey
    0.166   AustenJane         Emma
    0.203   AustenJane         Persuasion
    

The books nearest to an Austen novel in this measure are, as a rule, other
Austen novels. That is the single most important empirical fact in the field:
style is dominated by the author. We will lean on it, and also have to work
around it, in part 3.

## 4. Seeing the structure

Numbers are easier to trust when we can see them. Two standard pictures help: a
tree that joins the most similar texts step by step, and a scatter that spreads
the texts across their two largest axes of variation.

A tree of all 343 books would be unreadable, so we draw one for a handful of
authors with several books each. Watch where the books of one author fall.


```python
import matplotlib.pyplot as plt

pick = ["AustenJane", "DickensCharles", "DoyleArthur",
        "HaggardHRider", "StokerBram", "AlcottLouisa"]
sub = meta[meta.author.isin(pick)].groupby("author").head(3)

sub_corpus = pystylo.corpus_from_texts(load_texts(sub))
sub_mfw = pystylo.select_mfw(pystylo.frequency_table(sub_corpus), 100, 100)
sub_dist = pystylo.distance_matrix(sub_mfw, "wurzburg")

# Relabel the leaves so we can read them.
labels = (sub.set_index("slug").loc[sub_dist.index]
          .apply(lambda r: f"{r.author} | {r.title[:16]}", axis=1).values)
sub_dist.index = labels
sub_dist.columns = labels

pystylo.plot_dendrogram(sub_dist)
plt.tight_layout()
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_12_0.png)
    


The books sort themselves into tight clusters by author, with almost no mixing.
Cosine Delta on 100 function words is enough to recover authorship without ever
being told who wrote what.

Now the scatter. We run a principal component analysis, which is just a way of
flattening the 100-word fingerprints down to two dimensions for plotting, and we
colour the points by genre rather than by author.


```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

coords = PCA(n_components=2, random_state=0).fit_transform(
    StandardScaler().fit_transform(mfw100.values))

g = info.loc[mfw100.index, "genre"]
fig, ax = plt.subplots(figsize=(8, 6))
for genre in sorted(g.unique()):
    m = (g == genre).values
    ax.scatter(coords[m, 0], coords[m, 1], s=16, alpha=0.6, label=genre)
ax.legend(title="genre")
ax.set_xlabel("component 1")
ax.set_ylabel("component 2")
ax.set_title("343 novels on their two largest axes of style, coloured by genre")
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_14_0.png)
    


Coloured by genre the picture is a single overlapping cloud with only faint
structure. That is consistent with what the tree showed: the largest axes of
variation here are about authors, not genres. Genre is present but subtle, and
in part 3 we will measure just how subtle it is and why.

## 5. Which words mark a group

Function words tell authors apart. What tells genres apart? To check, we compare
the average word use of two genres and ask which words are most over-represented
in each. We use the full frequency table, keep words that appear across many
books in both groups, and rank by the ratio of average use.


```python
def distinctive(freqs, meta, column, group_a, group_b, min_share=0.4, top=12):
    info = meta.set_index("slug")
    a_slugs = info.index[info[column] == group_a]
    b_slugs = info.index[info[column] == group_b]
    A = freqs.loc[freqs.index.intersection(a_slugs)]
    B = freqs.loc[freqs.index.intersection(b_slugs)]
    # keep words used in at least min_share of the books in both groups
    keep = ((A > 0).mean() >= min_share) & ((B > 0).mean() >= min_share)
    A, B = A.loc[:, keep], B.loc[:, keep]
    ratio = (A.mean() + 1e-6) / (B.mean() + 1e-6)
    return ratio.sort_values(ascending=False).head(top), ratio.sort_values().head(top)

toward_children, toward_realist = distinctive(freqs, meta, "genre",
                                              "children", "realist")
print("words that lean towards children's fiction:")
print(", ".join(toward_children.index))
print("\nwords that lean towards realist fiction:")
print(", ".join(toward_realist.index))
```

    words that lean towards children's fiction:
    diamond, tin, lion, magic, tip, hook, warn, beasts, tail, carpet, animals, egg
    
    words that lean towards realist fiction:
    frank, perceived, affection, consideration, agreeable, weakness, conduct, apartment, tenderness, drawing-room, ideas, charming
    

These lists are content words, not function words. The words that separate
genres are about subject and setting, which is just what we would expect, and
the opposite of the function words that separate authors. Keeping this contrast
in mind is the key to reading the results in part 3.

(`pystylo` also has dedicated tools for distinctive words, such as `oppose` and
the Zeta measures, which are worth exploring once the basic idea is clear.)

## Where this goes next

We can now represent a library as numbers, measure distances, and see that
authorship dominates style while genre is faint. Part 3 turns these
observations into predictions, and asks the harder question: when a label looks
predictable, how do we know the prediction is real?
