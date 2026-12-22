# Corpus & tokenisation

Loading texts, splitting them into features (word or character n-grams), drawing
fixed-length samples, and removing stop words / pronouns.

!!! note "R stylo reference"
    `?load.corpus`, `?load.corpus.and.parse`, `?parse.corpus`, `?txt.to.words`,
    `?txt.to.words.ext`, `?txt.to.features`, `?make.ngrams`, `?make.samples`,
    `?delete.markup`, `?delete.stop.words`, `?stylo.pronouns`

## `load_corpus(directory, *, pattern="*.txt", encoding="utf-8", **tok)`

Load every file matching `pattern` in `directory` and tokenise it. Document names are
file names without extension; files are read in sorted order. `**tok` are the
`tokenize` options below. Mirrors stylo's `load.corpus.and.parse`.

## `corpus_from_texts(mapping, **tok)`

Build a `Corpus` from a `{name: raw_text}` mapping. Mirrors `parse.corpus`.

## `tokenize(text, *, lang="English.all", preserve_case=False, features="w", ngram_size=1, markup="plain")`

Turn a raw string into a list of feature tokens. `features` is `"w"` (words) or `"c"`
(characters); `ngram_size` groups consecutive tokens; `preserve_case=False` folds to
lower case (stylo's default); `markup` strips XML/TEI/HTML first (see `delete_markup`).

The default `lang="English.all"` matches stylo, whose `corpus.lang = NULL` default
resolves to `English.all`: intra-word hyphens (`fellow-citizens`, `vice-president`) and
clitic contractions (`don't` → `don^t`) are kept as single tokens. The other modes
mirror stylo's: `"English.contr"` keeps contractions but splits hyphens, and `"English"`
(the plain `txt.to.words` rule) splits both. Getting this wrong shifts the MFW boundary —
see `validation/federalist`, where it flipped a borderline paper.

!!! note "R stylo reference"
    `?txt.to.words` (plain rule, used by `"English"`), `?txt.to.words.ext`
    (`English.all` / `English.contr`), `?txt.to.features`.

## `delete_markup(text, markup_type="plain")`

Strip markup from raw text before tokenising, mirroring stylo's `delete.markup`.
`markup_type` is one of `"plain"` (no-op), `"xml"`, `"xml.drama"`, `"xml.notitles"`
or `"html"`. For the XML modes the TEI header is dropped (through `</teiHeader>`),
`<note>…</note>` is removed, then all tags; `xml.drama` also removes
`<speaker>…</speaker>` and `xml.notitles` also removes `<head>…</head>`. For `"html"`
the preamble through the `<body` line is dropped, anchors (`<a href…>…</a>`) are
removed, then all tags. Pass raw file text (newlines intact), or set `markup=` on
`tokenize` / `load_corpus` to apply it inline.

## `make_ngrams(tokens, n, *, features="w")`

Combine consecutive tokens into n-grams (words joined by a space, characters
concatenated). Mirrors `make.ngrams`.

## `sample_corpus(corpus, sample_size, *, sampling="normal", overlap=0, number_of_samples=None, random_state=None)`

Split each document into fixed-length samples. `sampling="normal"` takes consecutive
blocks (step `sample_size - overlap`, dropping a short remainder); `sampling="random"`
draws `number_of_samples` seeded blocks. Samples are named `"<doc>_<i>"`, preserving
the class label. Mirrors `make.samples`.

## `delete_stop_words(data, stop_words=None, *, lang=None)`

Remove stop words (e.g. pronouns) from a `Corpus`, a `{name: tokens}` mapping, a
frequency table (matching columns dropped), or a token list; the return type matches
the input. Pass `stop_words` directly, or `lang` to use stylo's built-in pronoun list.
To reproduce stylo's `delete.pronouns = TRUE`, call it on a **word**-tokenised corpus
*before* building n-grams.

```python
corpus = pystylo.delete_stop_words(corpus, lang="English")
```

## `stylo_pronouns(lang="English")` / `PRONOUNS`

Return stylo's built-in pronoun list for a language. `PRONOUNS` is the full mapping;
`English`, `French`, `German`, `Italian`, `Spanish`, `Latin`, `Dutch` and `Hungarian`
are ported verbatim from stylo 0.7.71. Mirrors `stylo.pronouns`.

!!! note "R stylo reference"
    `?delete.stop.words`, `?stylo.pronouns`

## `check_encoding(corpus_dir, *, pattern="*.txt")` / `change_encoding(corpus_dir, out_dir, *, to="utf-8", from_encoding=None, pattern="*.txt")`

Corpus encoding hygiene, mirroring stylo's `check.encoding` / `change.encoding`.
`check_encoding` guesses each file's encoding and returns an `EncodingReport`
(`.per_file`, `.dominant`, `.consistent`, `.outliers`). `change_encoding` rewrites a
folder into `out_dir` using encoding `to`, guessing the source per file unless
`from_encoding` is given; it never overwrites in place and preserves line breaks.

Detection uses [`charset-normalizer`](https://pypi.org/project/charset-normalizer/)
when installed (`pip install pystylo[encoding]`), with a BOM / UTF-8 / Latin-1
fallback otherwise, so results are behavioural rather than bit-identical to stylo's
`readr::guess_encoding`.

!!! note "R stylo reference"
    `?check.encoding`, `?change.encoding`

## The `Corpus` object

A dataclass wrapping `texts: Dict[str, List[str]]` (document name → token list), with
`len(corpus)` and `corpus.names`.
