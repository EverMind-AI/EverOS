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

Kana is outside jieba's dictionary: ``cut_for_search`` yields one character
per token, and the length floor then drops every character, so Japanese
words written in kana never reach the BM25 columns. After jieba's own
tokens are collected, each maximal run of kana is appended as overlapping
character bigrams. A run starts at a kana letter (Hiragana, Katakana or
half-width Katakana); the long-vowel mark, voiced / iteration marks and
half-width voicing marks only extend a run, so a ``・`` in a Chinese
transliterated name or a lone mark never becomes a token. Each run is
NFKC-normalized first, so half-width katakana and a base kana plus a
combining voiced mark fold to the same full-width form. The spacing
voiced / semi-voiced marks (U+309B, U+309C) end a run instead of
extending it: NFKC expands them to a space plus a combining mark, so
keeping them in a run would put a space inside a token. Stopwords are
matched against the NFKC-normalized kana tokens, so a custom stopword
must be given in full-width form. A one-character
run is kept as it stands, even when it is shorter than
``min_token_length``; bigrams honor the floor, so a floor above 2 excludes
them. When the text has no kana run the pass is skipped entirely, so
kana-free Chinese and English streams stay byte-identical, paying only a
single cheap regex scan.

Hangul is outside jieba's dictionary as well: ``cut_for_search`` yields one
syllable per token and the length floor drops it, so Korean words never
reach the BM25 columns. After jieba's tokens, each maximal run of precomposed
Hangul syllables (U+AC00..U+D7A3) is appended as overlapping character
bigrams; Jamo is not special-cased, and a one-syllable word is kept even
below ``min_token_length``. The pass is append-only, so Chinese and English
streams stay byte-identical.

Known Hangul limits: a one-syllable query (``눈``) does not match a longer
word whose only token is the bigram (``눈이``); bigrams can match unrelated
words that share two syllables; Hangul compatibility jamo (``ㅋㅋ``) and
decomposed (NFD) Hangul are not indexed. Bigrams honor
``min_token_length``, so a floor above 2 drops them.

Accented Latin, Greek, Cyrillic, Hebrew, Arabic, Devanagari and the other
space-delimited scripts in ``_WORD_SCRIPTS`` are outside jieba's dictionary
too, and it splits them into single characters: a Russian word vanished and
``São`` left nothing. After jieba's tokens, each whole word that holds such a
character is appended, NFC-normalized, so composed and decomposed accents
match. These are ordinary words, so the length floor and the stopwords apply.
The ASCII pieces jieba keeps from an accented word (``caf`` from ``café``)
stay in the stream. The pass is append-only and skipped for text without such
a character. Words are not stemmed, and scripts written without spaces (Thai,
Lao, Khmer, Burmese) are still not indexed.

Known limits: one-kana particles (``の``, ``を``) become tokens; bigrams
cross word boundaries and match unrelated words that share two kana
(``アプリ`` and ``プリンター`` share ``プリ``), which BM25 ranks below the
real match; single-kanji words such as ``猫`` stay unsearchable by keyword,
as in Chinese.
"""

from __future__ import annotations

import re
import unicodedata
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

# A kana run starts at a kana letter (Unicode Lo in the Hiragana,
# Katakana and half-width Katakana blocks), including the digraphs
# U+309F (ゟ) and U+30FF (ヿ). The long-vowel mark, voiced /
# iteration marks and half-width voicing marks only extend a run, so they
# never become tokens on their own and a ``・`` (U+30FB, used in Chinese
# transliterated names) never starts one. The spacing voiced /
# semi-voiced marks U+309B / U+309C are excluded from the continuation
# class: NFKC expands them to a space plus a combining mark, so keeping
# them in a run would put a space inside a token. Unassigned code points
# (U+3040, U+3097, U+3098) are excluded from both classes.
_KANA_RUN: Final[re.Pattern[str]] = re.compile(
    "[\u3041-\u3096\u309f\u30a1-\u30fa\u30ff\uff66-\uff6f\uff71-\uff9d]"
    "[\u3041-\u3096\u3099-\u309a\u309d-\u309f\u30a1-\u30fa\u30fc-\u30fe\u30ff\uff66-\uff9f]*"
)

# Space-delimited scripts jieba splits into single characters, as a character
# class body: accented Latin through Sinhala, Georgian, Ethiopic, and the
# Latin / Greek extended blocks. Vietnamese needs the latter.
_WORD_SCRIPTS: Final[str] = (
    "\u00c0-\u0dff\u10a0-\u10ff\u1200-\u139f\u1c80-\u1cbf\u1e00-\u1fff"
)
_WORD_SCRIPT: Final[re.Pattern[str]] = re.compile(f"[{_WORD_SCRIPTS}]")
_WORD_RUN: Final[re.Pattern[str]] = re.compile(f"[0-9A-Za-z{_WORD_SCRIPTS}]+")

# One precheck for every append pass. Chinese and English text fails this
# single scan and skips the kana, Hangul and word work, so their streams stay
# byte-identical and pay one regex scan rather than three.
_SCRIPT_RUN: Final[re.Pattern[str]] = re.compile(
    "[\u3041-\u3096\u309f\u30a1-\u30fa\u30ff\uff66-\uff6f\uff71-\uff9d\uac00-\ud7a3"
    f"{_WORD_SCRIPTS}]"
)


def _kana_runs(text: str) -> list[str]:
    """Maximal kana runs in ``text``, NFKC-normalized.

    NFKC folds half-width katakana to full-width (``ｺｰﾋｰ`` ->
    ``コーヒー``) and composes a base kana plus a combining voiced mark
    (``カ`` + U+3099 -> ``ガ``), so the same word tokenizes identically in
    either form. Returns ``[]`` when the text has no kana run.
    """
    return [unicodedata.normalize("NFKC", m.group()) for m in _KANA_RUN.finditer(text)]


def _tokens_for_kana_run(run: str) -> list[str]:
    """Overlapping character bigrams, or the character itself when it is alone."""
    if len(run) == 1:
        return [run]
    return [run[index : index + 2] for index in range(len(run) - 1)]


# Precomposed Hangul syllables (U+AC00..U+D7A3). Jamo is not special-cased.
# The run pattern doubles as the cheap precheck: Hangul-free text pays one
# scan and never builds the token list or this pass's set(out).
_HANGUL_RUN: Final[re.Pattern[str]] = re.compile("[\uac00-\ud7a3]+")


def _tokens_for_hangul_run(run: str) -> list[str]:
    """Overlapping character bigrams, or the syllable itself when it is alone."""
    if len(run) == 1:
        return [run]
    return [run[index : index + 2] for index in range(len(run) - 1)]


def _hangul_run_tokens(text: str) -> list[str]:
    """Bigram tokens for each maximal Hangul syllable run in ``text``."""
    return [
        token
        for match in _HANGUL_RUN.finditer(text)
        for token in _tokens_for_hangul_run(match.group())
    ]


def _script_words(text: str) -> list[str]:
    """Whole words of ``text`` holding a ``_WORD_SCRIPTS`` character.

    The blocks also carry punctuation (``،``, ``।``, ``×``), so a run is split
    at everything but letters, digits and combining marks. Marks stay: they
    are the vowel signs of the Indic scripts. A run of marks alone is no word.
    """
    words: list[str] = []
    for match in _WORD_RUN.finditer(text):
        run = unicodedata.normalize("NFC", match.group())
        spaced = "".join(
            char if unicodedata.category(char)[0] in "LMN" else " " for char in run
        )
        words.extend(
            word
            for word in spaced.split()
            if _WORD_SCRIPT.search(word) and any(char.isalnum() for char in word)
        )
    return words


def _kana_tokens_to_append(
    runs: Sequence[str],
    *,
    min_len: int,
    stopwords: frozenset[str],
    already: set[str],
) -> list[str]:
    """Kana tokens not already emitted by jieba.

    One-character runs skip the length floor. Bigrams still honor it, so a
    ``min_token_length`` above 2 excludes kana bigrams. Tokens jieba
    already kept are not repeated.
    """
    appended: list[str] = []
    for run in runs:
        for raw in _tokens_for_kana_run(run):
            tok = raw.lower()
            if tok in already or tok in stopwords:
                continue
            if len(tok) < min_len and len(tok) != 1:
                continue
            appended.append(tok)
    return appended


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
        # Every pass below is append-only. A single script scan skips them
        # all for Chinese and English: no run list, token list or
        # set(out) is built, so their streams stay byte-identical.
        if _SCRIPT_RUN.search(text):
            runs = _kana_runs(text)
            if runs:
                out.extend(
                    _kana_tokens_to_append(
                        runs,
                        min_len=self._min_len,
                        stopwords=self._stopwords,
                        already=set(out),
                    )
                )
            # Hangul runs after kana so a mixed Japanese/Korean input keeps
            # jieba first, kana next, Hangul last; `already` includes both
            # pools so nothing is emitted twice.
            if _HANGUL_RUN.search(text):
                out.extend(
                    _hangul_tokens_to_append(
                        text,
                        min_len=self._min_len,
                        stopwords=self._stopwords,
                        already=set(out),
                    )
                )
            # jieba already emitted one-letter words. The set is taken before
            # the loop, so a repeated word keeps each occurrence.
            already = set(out)
            for word in _script_words(text):
                tok = word.lower()
                if tok in already or tok in self._stopwords:
                    continue
                if len(tok) >= self._min_len:
                    out.append(tok)
        return out

    def tokenize_batch(self, texts: Sequence[str]) -> list[list[str]]:
        return [self.tokenize(t) for t in texts]
