# Tutorial: stylometry from scratch

This tutorial teaches computational stylometry from the ground up, for a reader
who has not met it before. It builds one idea in three steps: if we count how
often a writer uses common words, we get numbers that behave like a fingerprint,
and those numbers let us ask whether some label a text carries can be read off
its style.

The label does not have to be the author. It can be the period, the genre, the
author's gender, or a national tradition. The same pipeline answers all of these
questions, so the tutorial is really about one method and about how to use it
honestly: how to tell a real result from one that only looks real.

## The three parts

1. [**From words to numbers**](01-from-words-to-numbers.md). Turning a single
   sentence into word frequencies by hand, up to a small table of features.
2. [**Measuring and seeing style**](02-measuring-style.md). The whole corpus,
   distances between texts, a tree and a scatter, and which words mark authors
   as against genres.
3. [**Classifying by any category**](03-classifying-categories.md). Predicting a
   label from style, with a baseline and author-grouped cross-validation, the
   genre control, the problem of confounding, and an assignment.

Each part is a notebook. You can read the rendered copy here, or open the live
version in Google Colab from the badge at the top of each page and run every
cell yourself.

## The corpus

Parts 2 and 3 use a corpus of 343 public-domain novels from Project Gutenberg,
each labelled with its author, period, genre, the author's gender, and a
national tradition. It is built and checked reproducibly, and it is designed so
that you can see when an apparent signal is really a confound. Its construction
and the learnability of every label are documented with the corpus in the
[repository](https://github.com/markjhill/pystylo/tree/main/examples/tutorial).
