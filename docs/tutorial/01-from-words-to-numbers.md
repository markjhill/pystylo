# Stylometry, part 1: turning writing into numbers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/01_from_words_to_numbers.ipynb)

!!! note "Run it yourself"
    This page is a rendered copy of a notebook. Open it in [Google Colab](https://colab.research.google.com/github/markjhill/pystylo/blob/main/examples/tutorial/01_from_words_to_numbers.ipynb) to run every cell, or get the [notebook](https://github.com/markjhill/pystylo/blob/main/examples/tutorial/01_from_words_to_numbers.ipynb) from the repository.


Stylometry is the measurement of writing style. The idea we build on in this
series is simple to state: if we count how often a writer uses common words, we
get a set of numbers that behaves like a fingerprint. Those numbers let us ask
whether two texts resemble each other, and later whether some label we care
about (who wrote a text, when, in what genre) can be read off the style.

The approach has a long history. The best known early example is the study by
Mosteller and Wallace (1964) of the disputed *Federalist Papers*, which showed
that the rate of ordinary words such as "upon" and "while" could point to an
author. Modern work in the field is surveyed by Stamatatos (2009).

This first notebook stays small. We take a single sentence and turn it into
numbers by hand, so that nothing later feels like magic. By the end we will have
built one row of data and then a small table, which is the same shape every
later step uses.

**How to use this notebook.** Run the cells from top to bottom. On Google Colab,
run the setup cell first; it installs the `pystylo` library. Running locally
inside the repository needs no setup.

**What we do here**
1. Tokenise one sentence into words.
2. Count the words.
3. Turn counts into relative frequencies, and see why relative matters.
4. Collect a few texts into a small table of features.
5. Meet the distinction between function words and content words.


```python
# Setup (needed on Colab; harmless locally). Install pystylo if it is missing.
import sys, subprocess
try:
    import pystylo
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "git+https://github.com/markjhill/pystylo.git"], check=True)
    import pystylo
print("pystylo is ready")
```

    pystylo is ready
    

## 1. Start with one string

Before we touch a whole library of books, we work with one sentence. The first
thing we need is a way to split running text into words. In `pystylo` that job
is done by `tokenize`.


```python
sentence = ("It is a truth universally acknowledged, that a single man in "
            "possession of a good fortune, must be in want of a wife.")

tokens = pystylo.tokenize(sentence)   # split the sentence into a list of word tokens
tokens
```




    ['it',
     'is',
     'a',
     'truth',
     'universally',
     'acknowledged',
     'that',
     'a',
     'single',
     'man',
     'in',
     'possession',
     'of',
     'a',
     'good',
     'fortune',
     'must',
     'be',
     'in',
     'want',
     'of',
     'a',
     'wife']



Notice what `tokenize` did for us. It lowercased the text, split it on spaces
and punctuation, and returned a plain list of word tokens with the commas and
the full stop removed. A "token" is one occurrence of a word. The same word can
appear several times, and each appearance is its own token.

By default `pystylo` tokenises English and keeps only word tokens. We can see
how many tokens the sentence produced.


```python
print("number of tokens:", len(tokens))
print("first five tokens:", tokens[:5])
```

    number of tokens: 23
    first five tokens: ['it', 'is', 'a', 'truth', 'universally']
    

## 2. Count the words

A fingerprint is about how often things occur, so the next step is to count how
many times each word appears. Python's `Counter` does this directly.


```python
from collections import Counter

counts = Counter(tokens)      # a dictionary of word -> number of occurrences
counts.most_common(6)         # the six commonest words in this sentence
```




    [('a', 4), ('in', 2), ('of', 2), ('it', 1), ('is', 1), ('truth', 1)]



The commonest word in this one sentence is "a", which appears three times.
Already this is interesting: the words at the top of the list are not the
memorable ones ("fortune", "wife") but the small grammatical ones ("a", "of",
"in"). Hold that thought, because it is the heart of stylometry.

## 3. From counts to relative frequencies

Raw counts have a problem. A long novel will use "the" thousands of times and a
short story only a few hundred, yet that difference is mostly about length, not
style. To compare texts of different lengths fairly, we divide each count by the
total number of tokens. That gives a relative frequency: the share of the text
taken up by each word.


```python
total = len(tokens)
rel = {word: n / total for word, n in counts.items()}   # share of the text per word

for word in ["a", "of", "in", "fortune", "wife"]:
    print(f"{word:10} count={counts[word]}  relative={rel[word]:.3f}")
```

    a          count=4  relative=0.174
    of         count=2  relative=0.087
    in         count=2  relative=0.087
    fortune    count=1  relative=0.043
    wife       count=1  relative=0.043
    

So in this sentence the word "a" makes up about 12 per cent of all tokens. If we
measured another text the same way, we could line the two up word by word and
compare shares rather than raw counts.

## 4. Building a small table of features

A single number is not a fingerprint. The fingerprint is the whole profile: the
relative frequency of each of a chosen set of words. If we fix a short list of
words and record each text's share of them, every text becomes one row of
numbers over the same columns. That is the kind of table the rest of the series
uses.

Let us build it with three short passages by three different writers.


```python
import pandas as pd

passages = {
    "Austen":  ("It is a truth universally acknowledged, that a single man in "
                "possession of a good fortune, must be in want of a wife."),
    "Dickens": ("It was the best of times, it was the worst of times, it was "
                "the age of wisdom, it was the age of foolishness."),
    "Melville": ("Call me Ishmael. Some years ago, never mind how long "
                 "precisely, having little or no money in my purse, I thought "
                 "I would sail about a little and see the watery part of the world."),
}

# A fixed list of common words to use as our columns.
feature_words = ["the", "a", "of", "in", "it", "was", "i", "that", "and", "to"]

rows = {}
for name, text in passages.items():
    toks = pystylo.tokenize(text)
    counts = Counter(toks)
    n = len(toks)
    # one row: the relative frequency of each feature word in this passage
    rows[name] = {w: counts.get(w, 0) / n for w in feature_words}

table = pd.DataFrame(rows).T          # authors as rows, words as columns
table.round(3)
```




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
      <th>the</th>
      <th>a</th>
      <th>of</th>
      <th>in</th>
      <th>it</th>
      <th>was</th>
      <th>i</th>
      <th>that</th>
      <th>and</th>
      <th>to</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Austen</th>
      <td>0.000</td>
      <td>0.174</td>
      <td>0.087</td>
      <td>0.087</td>
      <td>0.043</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.043</td>
      <td>0.000</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Dickens</th>
      <td>0.167</td>
      <td>0.000</td>
      <td>0.167</td>
      <td>0.000</td>
      <td>0.167</td>
      <td>0.167</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>Melville</th>
      <td>0.057</td>
      <td>0.029</td>
      <td>0.029</td>
      <td>0.029</td>
      <td>0.000</td>
      <td>0.000</td>
      <td>0.057</td>
      <td>0.000</td>
      <td>0.029</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



This little table is the whole idea in miniature. Each row is a text. Each
column is a word. Each cell is that word's share of that text. Austen leans on
"of" and "a"; Dickens on "the", "it" and "was"; Melville on "i" and "the". None
of these are the words we would quote from the passages, yet they already pull
the three apart.

## 5. Function words and content words

The words that do the work above are what linguists call function words:
articles, prepositions, conjunctions and pronouns. They carry little subject
matter, we use them without thinking, and that is precisely why they are good
for style. A writer's rate of "of" or "that" is a habit, not a choice of topic.
Function words have been central to authorship work since Mosteller and Wallace,
and their role is discussed directly by Kestemont (2014).

Content words are the opposite: nouns, main verbs and adjectives such as
"fortune", "whale" or "money". They tell us what a text is about. They are less
useful for telling writers apart, but they will matter a great deal later when
we ask about genre, because genre is largely about subject.

We can see the split in our own sentence: its most frequent words are all
function words.


```python
print("most frequent words in the Austen sentence:")
for word, n in Counter(pystylo.tokenize(passages["Austen"])).most_common(6):
    print(f"  {word:12} {n}")
```

    most frequent words in the Austen sentence:
      a            4
      in           2
      of           2
      it           1
      is           1
      truth        1
    

## Where this goes next

We now have the core idea: a text goes in, and a row of word frequencies comes
out. In part 2 we scale this up from three sentences to a library of several
hundred novels, we measure how far apart their fingerprints are, and we start to
see which texts group together and what those groups track.

## References

- Mosteller, F. and Wallace, D. L. (1964). *Inference and Disputed Authorship: The Federalist*. Addison-Wesley.
- Kestemont, M. (2014). "Function Words in Authorship Attribution: From Black Magic to Theory?". *Proceedings of the 3rd Workshop on Computational Linguistics for Literature*, 59-66. <https://aclanthology.org/W14-0908/>
- Stamatatos, E. (2009). "A Survey of Modern Authorship Attribution Methods". *Journal of the American Society for Information Science and Technology* 60(3), 538-556. <https://doi.org/10.1002/asi.21001>
- Eder, M., Rybicki, J. and Kestemont, M. (2016). "Stylometry with R: A Package for Computational Text Analysis". *The R Journal* 8(1), 107-121. <https://journal.r-project.org/archive/2016/RJ-2016-007/index.html>
