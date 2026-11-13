"""Text analysis matching Lucene's EnglishAnalyzer closely enough for BM25.

Lowercase, split on non-word characters, drop the possessive ``'s``, remove Lucene's English
stopwords and apply the Porter stemmer.
"""

from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

# org.apache.lucene.analysis.en.EnglishAnalyzer.ENGLISH_STOP_WORDS_SET
LUCENE_STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their "
    "then there these they this to was will with".split()
)

_TOKEN = re.compile(r"\w+", re.UNICODE)
_POSSESSIVE = re.compile(r"'s\b")
_stemmer = snowballstemmer.stemmer("porter")


@lru_cache(maxsize=500_000)
def _stem(token: str) -> str:
    return _stemmer.stemWord(token)


def analyze(text: str) -> list[str]:
    text = _POSSESSIVE.sub("", text.lower())
    return [_stem(t) for t in _TOKEN.findall(text) if t not in LUCENE_STOPWORDS]
