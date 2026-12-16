"""Pronoun / stop-word deletion — stylo's ``delete.stop.words`` and ``stylo.pronouns``.

stylo removes a fixed per-language pronoun list from the *word* token stream
(``load.corpus.and.parse(delete.pronouns = TRUE)``). To match it, apply
:func:`delete_stop_words` to a word-tokenised corpus *before* building n-grams.

The pronoun tables below are ported verbatim from stylo 0.7.71 (``stylo.pronouns``),
lower-cased, with stylo's in-list duplicates removed (order preserved). Icelandic
is omitted because stylo returns the English list for it.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from .corpus import Corpus

#: Per-language pronoun lists, as used by stylo's ``delete.pronouns`` option.
PRONOUNS: Dict[str, Tuple[str, ...]] = {
    'English': (
        'he', 'her', 'hers', 'herself', 'him', 'himself', 'his', 'i', 'me', 'mine', 'my',
        'myself', 'our', 'ours', 'ourselves', 'she', 'thee', 'their', 'them', 'themselves',
        'they', 'thou', 'thy', 'thyself', 'us', 'we', 'ye', 'you', 'your', 'yours',
        'yourself',
    ),
    'French': (
        'je', 'me', 'moi', 'tu', 'te', 'toi', 'il', 'elle', 'le', 'la', 'lui', 'se', 'soi',
        'nous', 'vous', 'ils', 'elles', 'les', 'leur', 'eux',
    ),
    'German': (
        'ich', 'mich', 'mir', 'mein', 'meine', 'meiner', 'meines', 'du', 'dich', 'dir',
        'dein', 'deine', 'deiner', 'deines', 'er', 'sich', 'ihr', 'ihrer', 'ihn', 'ihnen',
        'sein', 'seiner', 'seines', 'seine', 'sie', 'wir', 'uns', 'unser', 'unsere', 'euch',
        'eure', 'euer',
    ),
    'Italian': (
        'ci', 'gli', 'io', 'la', 'le', 'lei', 'li', 'loro', 'lo', 'lui', 'me', 'mi', 'noi',
        'si', 'te', 'ti', 'tu', 'vi', 'voi', 'egli', 'ella', 'esso', 'essa', 'essi', 'esse',
        'mio', 'mia', 'miei', 'mie', 'tuo', 'tua', 'tuoi', 'tue', 'suo', 'sua', 'suoi',
        'sue', 'nostro', 'nostra', 'nostri', 'nostre', 'vostro', 'vostra', 'vostri',
        'vostre',
    ),
    'Spanish': (
        'yo', 'me', 'mí', 'tú', 'te', 'ti', 'usted', 'ud', 'le', 'lo', 'la', 'se', 'sí',
        'él', 'ella', 'nos', 'nosotros', 'nosotras', 'vosotros', 'vosotras', 'ustedes',
        'les', 'los', 'las', 'ellos', 'ellas', 'os', 'uds', 'vos',
    ),
    'Latin': (
        'ea', 'eae', 'eam', 'earum', 'eas', 'ego', 'ei', 'eis', 'eius', 'eo', 'eorum',
        'eos', 'eum', 'id', 'illa', 'illae', 'illam', 'illarum', 'illas', 'ille', 'illi',
        'illis', 'illius', 'illo', 'illorum', 'illos', 'illud', 'illum', 'is', 'me', 'mea',
        'meae', 'meam', 'mearum', 'meas', 'mei', 'meis', 'meo', 'meos', 'meorum', 'meum',
        'meus', 'mihi', 'nobis', 'nos', 'noster', 'nostra', 'nostrae', 'nostram',
        'nostrarum', 'nostras', 'nostri', 'nostris', 'nostro', 'nostros', 'nostrorum',
        'nostrum', 'sua', 'suae', 'suam', 'suarum', 'suas', 'sui', 'suis', 'suo', 'suos',
        'suorum', 'suum', 'suus', 'te', 'tibi', 'tu', 'tua', 'tuae', 'tuam', 'tuarum',
        'tuas', 'tui', 'tuis', 'tuo', 'tuos', 'tuorum', 'tuum', 'tuus', 'vester', 'vestra',
        'vestrae', 'vestram', 'vestrarum', 'vestras', 'vestri', 'vestris', 'vestro',
        'vestros', 'vestrorum', 'vestrum', 'vobis', 'vos',
    ),
    'Dutch': (
        'hij', 'haar', 'haarzelf', 'hijzelf', 'hemzelf', 'hem', 'ik', 'ikzelf', 'mijn',
        'mij', 'mijzelf', 'me', 'mezelf', 'zich', 'zichzelf', 'ons', 'onze', 'onszelf', 'u',
        'uw', 'uzelf', 'zij', 'zijzelf', 'wij', 'wijzelf', 'jij', 'jijzelf', 'jouw',
        'jouwe', 'jou', 'jouzelf', 'elkaar', 'hen', 'henzelf', 'hun', 'hunzelf', 'wie',
        'wat', 'welke',
    ),
    'Hungarian': (
        'annak', 'az', 'azzal', 'bele', 'belé', 'beléd', 'beléje', 'beléjük', 'belém',
        'belénk', 'belétek', 'belöle', 'belőled', 'belőlem', 'belőletek', 'belőlük',
        'belőlünk', 'benne', 'benned', 'bennem', 'bennetek', 'bennük', 'bennünk', 'én',
        'ennek', 'enyéim', 'enyém', 'enyémek', 'érte', 'érted', 'értem', 'értetek', 'értük',
        'értünk', 'ez', 'ezzel', 'hozzá', 'hozzád', 'hozzája', 'hozzájuk', 'hozzám',
        'hozzánk', 'hozzátok', 'maga', 'magáé', 'magáéi', 'maguk', 'maguké', 'magukéi',
        'mi', 'mieink', 'mienk', 'miénk', 'nála', 'nálad', 'nálam', 'nálatok', 'náluk',
        'nálunk', 'neked', 'nekem', 'neki', 'nekik', 'nektek', 'nekünk', 'ő', 'ők', 'ön',
        'öné', 'önéi', 'önnek', 'önnel', 'önök', 'önöké', 'önökéi', 'önökkel', 'önöknek',
        'övé', 'övéi', 'övéik', 'övék', 'rád', 'rája', 'rajta', 'rajtad', 'rajtam',
        'rajtatok', 'rajtuk', 'rajtunk', 'rájuk', 'rám', 'ránk', 'rátok', 'róla', 'rólad',
        'rólam', 'rólatok', 'róluk', 'rólunk', 'te', 'ti', 'tied', 'tiéd', 'tieid',
        'tieitek', 'tietek', 'tiétek', 'tőle', 'tőled', 'tőlem', 'töletek', 'tőlük',
        'tőlünk', 'vele', 'veled', 'velem', 'veletek', 'velük', 'velünk',
    ),
}

# stylo aliases: English.all / English.contr tokenise differently but share the
# English pronoun list.
PRONOUNS["English.contr"] = PRONOUNS["English"]
PRONOUNS["English.all"] = PRONOUNS["English"]

#: Languages with a built-in pronoun list.
SUPPORTED_PRONOUN_LANGS = tuple(PRONOUNS)


def stylo_pronouns(lang: str = "English") -> Tuple[str, ...]:
    """Return stylo's built-in pronoun list for ``lang`` (stylo's ``stylo.pronouns``)."""
    try:
        return PRONOUNS[lang]
    except KeyError:
        raise ValueError(
            f"no built-in pronoun list for {lang!r}; "
            f"known: {', '.join(sorted(PRONOUNS))}"
        ) from None


StopInput = Union[Corpus, Mapping[str, Sequence[str]], pd.DataFrame, Sequence[str]]


def delete_stop_words(
    data: StopInput,
    stop_words: Optional[Sequence[str]] = None,
    *,
    lang: Optional[str] = None,
):
    """Remove stop words (e.g. pronouns) from a dataset — stylo's ``delete.stop.words``.

    ``data`` may be a :class:`~pystylo.corpus.Corpus`, a ``{name: tokens}`` mapping,
    a documents-x-features frequency table (:class:`pandas.DataFrame`, whose matching
    columns are dropped), or a flat sequence of tokens. The return type matches the
    input. Supply ``stop_words`` directly, or pass ``lang`` to use stylo's built-in
    pronoun list for that language.

    To reproduce stylo's ``delete.pronouns = TRUE``, call this on a word-tokenised
    corpus before n-gramming: ``delete_stop_words(corpus, lang="English")``.
    """
    if stop_words is None:
        if lang is None:
            raise ValueError("pass stop_words, or lang to use a built-in pronoun list")
        stop_words = stylo_pronouns(lang)
    stop = set(stop_words)

    if isinstance(data, Corpus):
        return Corpus({n: [t for t in toks if t not in stop] for n, toks in data.texts.items()})
    if isinstance(data, pd.DataFrame):
        return data.loc[:, [c for c in data.columns if c not in stop]]
    if isinstance(data, Mapping):
        return {n: [t for t in toks if t not in stop] for n, toks in data.items()}
    return [t for t in data if t not in stop]
