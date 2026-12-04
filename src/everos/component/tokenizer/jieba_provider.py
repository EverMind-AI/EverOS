"""Jieba-based tokenizer — covers CJK + English mixed content.

Uses ``jieba.cut_for_search`` (search-mode segmentation: yields both the
greedy max-match segment and its finer sub-segments for compound CJK
words). Same mode as the legacy enterprise keyword-search path uses on
the query side — keeping cascade write and search query symmetric is
the hard contract for BM25 recall to work.

After segmentation we drop:

* whitespace / empty tokens (so the join-on-space output stays clean),
* tokens shorter than ``min_token_length`` (default 2 — same threshold
  enterprise's ``filter_stopwords(min_length=2)`` uses; single-char
  fragments mostly hurt BM25 precision),
* tokens in a small bilingual stopword set (Chinese function words +
  English articles / prepositions / aux verbs).

Hangul is outside jieba's dictionary: ``cut_for_search`` yields one syllable
per token, and the length floor then drops every syllable. After jieba's own
tokens are collected, each maximal run of Hangul syllables (U+AC00..U+D7A3)
is appended as overlapping character bigrams. A one-syllable run is a whole
word and is kept even when it is shorter than ``min_token_length``. English
and Chinese streams stay byte-identical because this pass only appends.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Final

with warnings.catch_warnings():
    # jieba 0.42.1 (its last release; unmaintained) ships regex string
    # literals with invalid escape sequences. Python >= 3.12 flags these as
    # SyntaxWarning at first-import compile time (before the .pyc is cached),
    # leaking noise on a user's first run. The warnings are harmless and out
    # of our control, so we suppress them at the single jieba import site.
    # See https://github.com/EverMind-AI/EverOS/issues/304.
    warnings.simplefilter("ignore", SyntaxWarning)
    import jieba

# Small bilingual stopword set. Intentionally tight (not a full
# Chinese stopword list) so the behaviour is predictable; callers
# tuning recall can subclass / extend.
_DEFAULT_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        # English — articles / prepositions / aux verbs that dominate BM25
        # idf-noise but add no recall value.
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "if",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        # Chinese — function words / particles. ``cut_for_search`` emits
        # these as single-char tokens anyway, and the min_length=2 floor
        # would drop most; listing them explicitly makes the intent clear
        # and is a no-op when min_length filtering also kicks in.
        "的",
        "了",
        "和",
        "是",
        "在",
        "我",
        "你",
        "他",
        "她",
        "它",
        "也",
        "都",
        "就",
        "还",
        "或",
        "及",
        "与",
        "对",
        "把",
        "被",
        "有",
        "没",
        "不",
        "啊",
        "吗",
        "呢",
        "吧",
        "哦",
    }
)

_DEFAULT_MIN_TOKEN_LENGTH: Final[int] = 2

# Precomposed Hangul syllables (U+AC00..U+D7A3). Jamo is not special-cased.
_HANGUL_SYLLABLE_FIRST: Final[int] = 0xAC00
_HANGUL_SYLLABLE_LAST: Final[int] = 0xD7A3


def _is_hangul_syllable(char: str) -> bool:
    code = ord(char)
    return _HANGUL_SYLLABLE_FIRST <= code <= _HANGUL_SYLLABLE_LAST


def _tokens_for_hangul_run(run: str) -> list[str]:
    """Overlapping character bigrams, or the syllable itself when it is alone."""
    if len(run) == 1:
        return [run]
    return [run[index : index + 2] for index in range(len(run) - 1)]


def _hangul_run_tokens(text: str) -> list[str]:
    """Bigram tokens for each maximal Hangul syllable run in ``text``."""
    tokens: list[str] = []
    start: int | None = None
    for index, char in enumerate(text):
        if _is_hangul_syllable(char):
            if start is None:
                start = index
            continue
        if start is not None:
            tokens.extend(_tokens_for_hangul_run(text[start:index]))
            start = None
    if start is not None:
        tokens.extend(_tokens_for_hangul_run(text[start:]))
    return tokens


def _hangul_tokens_to_append(
    text: str,
    *,
    min_len: int,
    stopwords: frozenset[str],
    already: set[str],
) -> list[str]:
    """Hangul tokens not already emitted by jieba.

    One-syllable words skip the length floor. Bigrams still honor it. Tokens
    jieba already kept are not repeated.
    """
    appended: list[str] = []
    for raw in _hangul_run_tokens(text):
        tok = raw.lower()
        if tok in already or tok in stopwords:
            continue
        if len(tok) < min_len and len(tok) != 1:
            continue
        appended.append(tok)
    return appended


class JiebaTokenizer:
    """Tokenizer that calls into ``jieba.cut_for_search`` and filters."""

    def __init__(
        self,
        *,
        min_token_length: int = _DEFAULT_MIN_TOKEN_LENGTH,
        extra_stopwords: frozenset[str] | None = None,
    ) -> None:
        # Touching ``jieba.initialize()`` here would force eager dict load
        # at import time and balloon test-collection latency. ``jieba.cut*``
        # lazy-loads on first call instead.
        self._min_len = min_token_length
        self._stopwords = (
            _DEFAULT_STOPWORDS | extra_stopwords
            if extra_stopwords
            else _DEFAULT_STOPWORDS
        )

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        out: list[str] = []
        for raw in jieba.cut_for_search(text):
            tok = raw.strip().lower()
            if not tok or tok.isspace():
                continue
            if len(tok) < self._min_len:
                continue
            if tok in self._stopwords:
                continue
            out.append(tok)
        # Append only. Jieba's own tokens stay in front, unchanged, so
        # English and Chinese streams stay byte-identical.
        out.extend(
            _hangul_tokens_to_append(
                text,
                min_len=self._min_len,
                stopwords=self._stopwords,
                already=set(out),
            )
        )
        return out

    def tokenize_batch(self, texts: Sequence[str]) -> list[list[str]]:
        return [self.tokenize(t) for t in texts]
