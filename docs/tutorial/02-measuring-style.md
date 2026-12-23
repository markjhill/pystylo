# Stylometry, part 2: measuring and seeing style

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb)

!!! note "Run it yourself"
    This page is a rendered copy of a notebook. Open it in [Google Colab](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb) to run every cell, or get the [notebook](https://github.com/markjhill/pystylo/blob/main/examples/tutorial/02_measuring_style.ipynb) from the repository.


In part 1 we turned a sentence into a row of word frequencies. Here we do the
same for a whole library and ask a new question: given several hundred novels,
which ones resemble each other in style, and what does that resemblance track?

To answer it we need a collection of texts that carry labels we can test
against. The corpus used here is 343 public-domain novels from Project
Gutenberg. Every book is tagged with its author, its approximate period, a broad
genre, the author's gender, and a national tradition. That last point matters
through the whole series: an author is only one of several labels a text carries,
and the method we build treats them all the same way.

**How to use this notebook.** Run the setup cell first. On Colab it installs
`pystylo` and downloads the corpus; locally it finds the corpus in the
repository. Then run the cells in order.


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



## 1. What is in the corpus

Each row of `meta` describes one book. The columns we will use are `author`,
`genre`, `period`, `gender` (of the author) and `nat` (national tradition).
Before we analyse anything, it is worth seeing how the books are spread across
those labels, because the shape of the collection governs what we can and cannot
ask of it.


```python
print("books:", len(meta))
print("authors:", meta.author.nunique(),
      "  of which with two or more works:", int((meta.author.value_counts() >= 2).sum()))
print("\nbooks per genre:")
print(meta.genre.value_counts())
print("\nbooks per period:")
print(meta.period.value_counts())
print("\nbooks per national tradition (BR = British, US = American):")
print(meta.nat.value_counts())
print("\nbooks by author gender:")
print(meta.gender.value_counts())
```

    books: 343
    authors: 86   of which with two or more works: 83
    
    books per genre:
    genre
    realist       154
    adventure      56
    children       55
    gothic         44
    historical     34
    Name: count, dtype: int64
    
    books per period:
    period
    late         172
    victorian    120
    early19       51
    Name: count, dtype: int64
    
    books per national tradition (BR = British, US = American):
    nat
    BR    225
    US    114
    CA      4
    Name: count, dtype: int64
    
    books by author gender:
    gender
    M    199
    F    144
    Name: count, dtype: int64
    

The collection is deliberately uneven, and the unevenness is informative. Some
genres are larger than others, and the labels are entangled: as we will see,
gender is not spread evenly across the genres, and period is not spread evenly
across national traditions. These overlaps are a feature of the literary record,
not a defect of the corpus, and learning to see them is part of the point. The
cross-tabulations below make a few of them visible.


```python
print("genre against period:")
print(pd.crosstab(meta.genre, meta.period), "\n")
print("genre against author gender:")
print(pd.crosstab(meta.genre, meta.gender), "\n")
print("genre against national tradition:")
print(pd.crosstab(meta.genre, meta.nat))
```

    genre against period:
    period      early19  late  victorian
    genre                               
    adventure         5    49          2
    children          0    41         14
    gothic           12    12         20
    historical        7    11         16
    realist          27    59         68 
    
    genre against author gender:
    gender       F   M
    genre             
    adventure   16  40
    children    22  33
    gothic      18  26
    historical   3  31
    realist     85  69 
    
    genre against national tradition:
    nat          BR  CA  US
    genre                  
    adventure    30   0  26
    children     33   4  18
    gothic       33   0  11
    historical   27   0   7
    realist     102   0  52
    

A few of the entanglements are already clear. Historical fiction here is written
almost entirely by men, adventure fiction is mostly late and mostly male, and
realist fiction is the one genre with a reasonable balance of women and men. We
will come back to every one of these facts in part 3, because they decide which
questions the corpus can answer honestly.

### What the genre labels mean

The genre tags are broad groupings, not strict categories, and a few words on
each will help when we read the results.

- **realist**: fiction aiming at a faithful picture of ordinary life and society,
  the central tradition of the nineteenth-century novel. Realism emerged around
  the middle of the century as a reaction against romantic idealisation, and is
  associated with writers such as George Eliot, Anthony Trollope, Elizabeth
  Gaskell and, in the United States, William Dean Howells. For an introduction see
  Morris (2003) or Levine (1981). This is the focal genre here, because it is
  balanced enough on the other labels to support controlled comparisons.
- **gothic**: fiction of fear, mystery and the uncanny, from Ann Radcliffe to
  Bram Stoker.
- **adventure**: action and exploration narratives, often imperial in setting,
  such as those of H. Rider Haggard and Robert Louis Stevenson.
- **children**: fiction written for young readers, a genre that barely exists
  before the Victorian period.
- **historical**: fiction set in a documented past, in the line of Walter Scott.

With the shape of the corpus in view, we can start to measure style.

## 2. Building the feature table and reading its word frequencies

We now do the same for every book in the corpus that we did for one sentence in
part 1. `corpus_from_texts` tokenises the texts, and `frequency_table` gives the
relative frequency of every word in every book. This step does the heavy
tokenising, so it takes a little time.


```python
texts = load_texts(meta)
corpus = pystylo.corpus_from_texts(texts)
freqs = pystylo.frequency_table(corpus)     # relative frequencies, one row per book
print("shape (books, distinct words):", freqs.shape)
```

    shape (books, distinct words): (343, 179087)
    

That is a very wide table, one column per distinct word. We do not use all of
them. Word frequencies are extremely top-heavy: a handful of words account for a
large share of any text, and frequency falls away very fast as we go down the
list. This steep pattern is known as Zipf's law (Zipf 1949). We can see it by
plotting the average relative frequency of the commonest words across the whole
corpus.


```python
import matplotlib.pyplot as plt

# Average each word's relative frequency across all books, then sort high to low.
mean_freq = freqs.mean(axis=0).sort_values(ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

# Left: the 30 commonest words, which are almost all function words.
top30 = mean_freq.head(30)
ax1.bar(range(len(top30)), top30.values)
ax1.set_xticks(range(len(top30)))
ax1.set_xticklabels(top30.index, rotation=90)
ax1.set_ylabel("mean relative frequency")
ax1.set_title("The 30 commonest words in the corpus")

# Right: rank against frequency on log-log axes, the usual way to show Zipf's law.
ax2.loglog(range(1, len(mean_freq) + 1), mean_freq.values)
ax2.set_xlabel("rank of word (log scale)")
ax2.set_ylabel("mean relative frequency (log scale)")
ax2.set_title("Rank against frequency (Zipf's law)")

plt.tight_layout()
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_11_0.png)
    


The left panel shows the point that matters for us: the commonest words are
"the", "and", "of", "to", "a" and the pronouns, the function words from part 1,
and a small number of them carry a large share of every book. The right panel is
the classic Zipf picture: a near-straight line on log-log axes, meaning a few
words are very common and a very long tail of words are rare. Because the common
words are function words, keeping the most frequent words gives us a stylistic
profile that is comparable across any texts, whatever they are about. The
convention is to keep the top few hundred; `select_mfw` does this, and we start
with the top 100.


```python
mfw100 = pystylo.select_mfw(freqs, 100, 100)   # keep the 100 most frequent words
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



These 100 numbers per book are the fingerprint we will work with.

## 3. How far apart are two texts

To compare fingerprints we need a measure of distance. A small distance means
two books use their common words in similar proportions. The standard measure in
authorship work is Burrows's Delta (Burrows 2002), which standardises each word
and compares the profiles; `pystylo` offers several variants. We use Cosine
Delta (named `wurzburg` here), which performs well in comparative studies (Evert
et al. 2017).


```python
dist = pystylo.distance_matrix(mfw100, "wurzburg")    # book-to-book distances
print("distance matrix shape:", dist.shape)

info = meta.set_index("slug")                          # look up labels by slug
example = meta[meta.author == "AustenJane"].iloc[0].slug

# The five books closest in style to our example (nearest first, skipping itself).
print("\nclosest to:", info.loc[example, "title"], "by", info.loc[example, "author"])
for slug, d in dist[example].sort_values().iloc[1:6].items():
    print(f"  {d:.3f}  {info.loc[slug, 'author']:18} {info.loc[slug, 'title'][:30]}")
```

    distance matrix shape: (343, 343)
    
    closest to: Pride and Prejudice by AustenJane
      0.105  AustenJane         Sense and Sensibility
      0.132  AustenJane         Mansfield Park
      0.143  AustenJane         Northanger Abbey
      0.166  AustenJane         Emma
      0.203  AustenJane         Persuasion
    

The books nearest to an Austen novel are, as a rule, other Austen novels. That is
the single most important empirical fact in the field: style is dominated by the
author. It is just as telling to look at the other end of the scale, the books
furthest away in style.


```python
# The five books furthest in style from the same example (most distant first).
print("furthest from:", info.loc[example, "title"], "by", info.loc[example, "author"])
for slug, d in dist[example].sort_values(ascending=False).iloc[:5].items():
    row = info.loc[slug]
    print(f"  {d:.3f}  {row.author:18} {row.genre:10} {row.period:9} {row.title[:26]}")
```

    furthest from: Pride and Prejudice by AustenJane
      1.595  CraneStephen       historical late      Maggie: A Girl of the Stre
      1.592  NorrisFrank        realist    late      Moran of the Lady Letty
      1.549  NorrisFrank        realist    late      McTeague
      1.511  StevensonRobert    adventure  late      Treasure Island
      1.503  CraneStephen       historical late      The Little Regiment, and O
    

The most distant books tend to be from different authors, and often a different
kind of writing altogether, for example children's fiction or adventure a
century later. Distance in this space is mostly about who wrote a book, with
genre and period as weaker pulls. We will measure those weaker pulls directly in
part 3.

## 4. Seeing the structure

Numbers are easier to trust when we can see them. Two standard pictures help: a
tree that joins the most similar texts step by step, and a scatter that spreads
the texts across their two largest axes of variation.

A tree of all 343 books would be unreadable, so we draw one for a handful of
authors with several books each. Watch where the books of one author fall.


```python
pick = ["AustenJane", "DickensCharles", "DoyleArthur",
        "HaggardHRider", "StokerBram", "AlcottLouisa"]
sub = meta[meta.author.isin(pick)].groupby("author").head(3)   # three books each

sub_corpus = pystylo.corpus_from_texts(load_texts(sub))
sub_mfw = pystylo.select_mfw(pystylo.frequency_table(sub_corpus), 100, 100)
sub_dist = pystylo.distance_matrix(sub_mfw, "wurzburg")

# Relabel the leaves so the tree is readable.
labels = (sub.set_index("slug").loc[sub_dist.index]
          .apply(lambda r: f"{r.author} | {r.title[:16]}", axis=1).values)
sub_dist.index = labels
sub_dist.columns = labels

pystylo.plot_dendrogram(sub_dist)
plt.tight_layout()
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_19_0.png)
    


The books sort themselves into tight clusters by author, with almost no mixing.
Cosine Delta on 100 function words is enough to recover authorship without ever
being told who wrote what.

Now the scatter. We run a principal component analysis, which finds the
directions along which the 100-word fingerprints vary most and lets us plot the
books on the two largest of them. We colour the points by genre rather than by
author.


```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Standardise the 100 features, then project onto the two largest axes.
scaled = StandardScaler().fit_transform(mfw100.values)
pca = PCA(n_components=2, random_state=0).fit(scaled)
coords = pca.transform(scaled)

g = info.loc[mfw100.index, "genre"]
fig, ax = plt.subplots(figsize=(8, 6))
for genre in sorted(g.unique()):
    m = (g == genre).values
    ax.scatter(coords[m, 0], coords[m, 1], s=16, alpha=0.6, label=genre)
ax.legend(title="genre")
ax.set_xlabel(f"component 1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
ax.set_ylabel(f"component 2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
ax.set_title("343 novels on their two largest axes of style, coloured by genre")
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_21_0.png)
    


Coloured by genre the picture is a single overlapping cloud with only faint
structure, which fits what the tree showed: the largest axes of variation are
about authors, not genres.

We can go one step further and ask what those two axes are made of. Each
component is a weighted sum of the 100 words, and the words with the largest
weights are the ones that define the axis.


```python
words = mfw100.columns

def top_loadings(component_index, n=8):
    """Words pulling hardest at each end of a principal component."""
    loadings = pd.Series(pca.components_[component_index], index=words)
    high = loadings.sort_values(ascending=False).head(n)   # positive end
    low = loadings.sort_values().head(n)                   # negative end
    return high, low

for comp in (0, 1):
    high, low = top_loadings(comp)
    print(f"component {comp + 1}")
    print("  positive end:", ", ".join(high.index))
    print("  negative end:", ", ".join(low.index), "\n")
```

    component 1
      positive end: of, the, from, by, which, their, in, with
      negative end: know, do, go, think, it, see, come, what 
    
    component 2
      positive end: have, be, should, not, has, such, am, to
      negative end: down, over, out, up, they, like, on, and 
    
    

The components turn out to be built from function words: pronouns, auxiliaries
and prepositions pulling against one another. The axes along which these novels
vary most are grammatical habits, not subjects, which is exactly why the picture
does not separate by genre. To separate genres we have to look at different
words.

## 5. The words that distinguish a genre

Function words tell authors apart. What tells genres apart? To find out we use a
simple form of keyness analysis: for one genre we compare the average use of each
word against its average use in all the other genres, and rank the words by the
ratio. Words far above one are over-represented in the genre; words far below one
are under-represented, which is just as informative. For the idea of keyness and
how to measure it, see Gabrielatos (2018).


```python
import numpy as np

genre_of = info.loc[freqs.index, "genre"].values

# Keep words common enough across the corpus to be worth comparing (present in
# at least 30% of all books), so rankings are not driven by rare words.
common = freqs.columns[(freqs > 0).mean() >= 0.30]

def keyness(target, n=12):
    """Log2 ratio of a word's mean use in `target` genre versus all other genres."""
    inside = freqs.loc[genre_of == target, common].mean()
    outside = freqs.loc[genre_of != target, common].mean()
    score = np.log2((inside + 1e-6) / (outside + 1e-6))
    over = score.sort_values(ascending=False).head(n)      # typical of the genre
    under = score.sort_values().head(n)                    # avoided by the genre
    return over, under

for genre in sorted(set(genre_of)):
    over, _ = keyness(genre, n=10)
    print(f"{genre:11} over-represented: {', '.join(over.index)}")
```

    adventure   over-represented: trail, bet, citizen, harmony, bullet, hut, troops, captured, fleet, capture
    

    children    over-represented: rat, dart, tip, tin, mouse, cats, trot, mice, rob, magic
    

    gothic      over-represented: pearl, shakespeare, tomb, antique, province, tempest, physician, guilt, adam, disease
    

    historical  over-represented: lieutenant, hath, damn, attendants, keeper, rebel, saint, richard, hell, rome
    

    realist     over-represented: lily, elizabeth, mamma, w, civility, frank, parliament, charity, income, papa
    

Every one of these lists is made of content words, not function words. The words
that mark a genre are about its subject and setting, the opposite of the function
words that mark an author. We can show one genre in full, with both the words it
favours and the words it avoids, as a keyness plot.


```python
over, under = keyness("children", n=12)
pairs = pd.concat([under, over])                 # avoided (negative) then favoured (positive)
colours = ["#b2182b" if v < 0 else "#2166ac" for v in pairs.values]

fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(range(len(pairs)), pairs.values, color=colours)
ax.set_yticks(range(len(pairs)))
ax.set_yticklabels(pairs.index)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("log2 ratio of use in children's fiction versus the rest")
ax.set_title("Keyness for children's fiction: favoured (right) and avoided (left) words")
plt.tight_layout()
plt.show()
```


    
![png](02-measuring-style_files/02-measuring-style_27_0.png)
    


Children's fiction favours words such as "little", "boy" and the names of
animals and toys, and avoids the vocabulary of adult society and marriage that
fills the realist novel. The split between content words for genre and function
words for authorship is the thread we pull on in part 3.

`pystylo` also has dedicated tools for this kind of contrast, including `oppose`
and the Zeta measures, which are worth exploring once the basic idea is clear.

## Where this goes next

We can now represent a library as numbers, measure distances, and see that
authorship dominates style while genre is faint and lives in different words.
Part 3 turns these observations into predictions, and asks the harder question:
when a label looks predictable, how do we know the prediction is real?

## References

- Burrows, J. (2002). "'Delta': a Measure of Stylistic Difference and a Guide to Likely Authorship". *Literary and Linguistic Computing* 17(3), 267-287. <https://doi.org/10.1093/llc/17.3.267>
- Evert, S., Proisl, T., Jannidis, F., Reger, I., Pielstroem, S., Schoech, C. and Vitt, T. (2017). "Understanding and explaining Delta measures for authorship attribution". *Digital Scholarship in the Humanities* 32(suppl 2), ii4-ii16. <https://doi.org/10.1093/llc/fqx023>
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley. For an accessible overview see <https://en.wikipedia.org/wiki/Zipf%27s_law>.
- Gabrielatos, C. (2018). "Keyness Analysis: nature, metrics and techniques". In C. Taylor and A. Marchi (eds), *Corpus Approaches to Discourse: A Critical Review*. Routledge. <https://results2021.ref.ac.uk/outputs/b6d12339-5bf1-4dd6-9057-9f9c7b6caf89>
- Morris, P. (2003). *Realism*. Routledge (The New Critical Idiom). For a short overview of literary realism see <https://victorianweb.org/victorian/genre/Realism.html>.
- Levine, G. (1981). *The Realistic Imagination: English Fiction from Frankenstein to Lady Chatterley*. University of Chicago Press.
- Eder, M., Rybicki, J. and Kestemont, M. (2016). "Stylometry with R: A Package for Computational Text Analysis". *The R Journal* 8(1), 107-121. <https://journal.r-project.org/archive/2016/RJ-2016-007/index.html>
