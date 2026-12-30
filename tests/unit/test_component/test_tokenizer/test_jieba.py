"""Unit tests for :class:`JiebaTokenizer`.

Verify the contract that callers downstream depend on:

* clean token list (no whitespace, no empty strings),
* CJK + ASCII pass-through under ``cut_for_search`` segmentation,
* default stopword + ``min_length=2`` filter applied,
* batch preserves order.

The tokenizer is symmetric — cascade write side and search query side
both go through this code path, so changes here change BM25 recall on
both ends.

``JiebaTokenizer`` is imported inside each test (not at module level)
because ``jieba==0.42.1`` contains invalid escape sequences that
Python 3.12 treats as DeprecationWarning; our strict
``filterwarnings=["error"]`` converts those to errors during pytest
collection.  Deferring the import to test-run time lets the per-module
``ignore`` filter take effect.
"""

from __future__ import annotations

import warnings

import pytest

from everos.component.tokenizer import build_tokenizer


def _make_tokenizer(**kwargs):
    """Import JiebaTokenizer at call time, suppressing jieba's warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid escape sequence", DeprecationWarning)
        from everos.component.tokenizer.jieba_provider import JiebaTokenizer

    return JiebaTokenizer(**kwargs)


@pytest.fixture(autouse=True)
def _suppress_jieba_warnings():
    """Suppress jieba's invalid-escape DeprecationWarnings for all tests."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid escape sequence", DeprecationWarning)
        yield


def test_tokenize_returns_list_for_english() -> None:
    tokens = _make_tokenizer().tokenize("hello world")
    assert tokens == ["hello", "world"]


def test_tokenize_drops_pure_whitespace() -> None:
    """Whitespace-only tokens never reach the BM25 column."""
    tokens = _make_tokenizer().tokenize("foo   bar")
    assert all(t.strip() for t in tokens)


def test_tokenize_empty_input() -> None:
    assert _make_tokenizer().tokenize("") == []


def test_tokenize_cjk_keeps_multichar_words() -> None:
    """``cut_for_search`` keeps multi-character compounds usable by BM25."""
    tokens = _make_tokenizer().tokenize("我爱北京天安门")
    # Single-char tokens (我 / 爱) are filtered by min_length=2 (and 我
    # is also in the default stopword set). Multi-char compounds survive.
    assert "我" not in tokens
    assert "爱" not in tokens
    assert "北京" in tokens
    assert any(t in {"天安门", "天安"} for t in tokens)


def test_tokenize_drops_default_english_stopwords() -> None:
    tokens = _make_tokenizer().tokenize("the quick brown fox")
    assert "the" not in tokens
    assert "quick" in tokens
    assert "brown" in tokens
    assert "fox" in tokens


def test_tokenize_drops_short_tokens_below_min_length() -> None:
    """Single-char ASCII tokens are dropped by the default ``min_length=2``."""
    tokens = _make_tokenizer().tokenize("a quick b run")
    assert "a" not in tokens
    assert "b" not in tokens
    assert "quick" in tokens
    assert "run" in tokens


def test_tokenize_is_case_insensitive() -> None:
    """Lowercasing is part of the symmetric contract."""
    tokens = _make_tokenizer().tokenize("HELLO World")
    assert tokens == ["hello", "world"]


def test_extra_stopwords_extend_defaults() -> None:
    tk = _make_tokenizer(extra_stopwords=frozenset({"hello"}))
    tokens = tk.tokenize("hello world")
    assert "hello" not in tokens
    assert "world" in tokens


def test_custom_min_token_length_relaxes_filter() -> None:
    """Lower ``min_length`` lets shorter tokens through.

    Stopword filter still applies — even at ``min_length=1`` the English
    article ``"a"`` stays filtered because it's in the default stopwords.
    """
    tokens = _make_tokenizer(min_token_length=1).tokenize("a quick b")
    # 'a' is in the default English stopword set even at min_length=1.
    assert "a" not in tokens
    assert "b" in tokens
    assert "quick" in tokens


def test_tokenize_batch_preserves_order() -> None:
    tk = _make_tokenizer()
    out = tk.tokenize_batch(["foo bar", "baz", ""])
    assert len(out) == 3
    assert out[2] == []


def test_build_tokenizer_returns_jieba_default() -> None:
    """Factory exposes the same JiebaTokenizer the cascade handler uses."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid escape sequence", DeprecationWarning)
        from everos.component.tokenizer.jieba_provider import JiebaTokenizer

    assert isinstance(build_tokenizer(), JiebaTokenizer)


def test_tokenize_kana_katakana_word_is_overlapping_bigrams() -> None:
    """A katakana word is indexed as overlapping character bigrams."""
    assert _make_tokenizer().tokenize("デフェンス") == [
        "デフ",
        "フェ",
        "ェン",
        "ンス",
    ]


def test_tokenize_kana_hiragana_only_text() -> None:
    """Hiragana-only text survives instead of tokenizing to nothing."""
    assert _make_tokenizer().tokenize("ひらがなだけのぶん") == [
        "ひら",
        "らが",
        "がな",
        "なだ",
        "だけ",
        "けの",
        "のぶ",
        "ぶん",
    ]


def test_tokenize_kana_okurigana_run_after_kanji() -> None:
    """The kana run of a kanji + kana word is indexed even when jieba drops it."""
    assert _make_tokenizer().tokenize("食べる") == ["べる"]


def test_tokenize_kana_mixed_with_kanji_compounds() -> None:
    """Jieba's kanji compounds stay first; kana bigrams are appended."""
    assert _make_tokenizer().tokenize("東京タワーに行きました") == [
        "東京",
        "タワ",
        "ワー",
        "ーに",
        "きま",
        "まし",
        "した",
    ]


def test_tokenize_kana_halfwidth_katakana_normalizes_to_fullwidth() -> None:
    """Half-width katakana folds to full-width, so both widths match."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("ﾃﾞﾌｪﾝｽ") == [
        "デフ",
        "フェ",
        "ェン",
        "ンス",
    ]
    assert tokenizer.tokenize("ﾃﾞﾌｪﾝｽ") == tokenizer.tokenize("デフェンス")
    assert tokenizer.tokenize("ｺｰﾋｰ") == tokenizer.tokenize("コーヒー")


def test_kana_runs_start_at_letters_and_normalize() -> None:
    """Runs start at a kana letter; marks only extend one.

    ``・`` and the lone marks in this input start no run, and the
    half-width run folds to the same full-width run as ``コーヒー``.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "invalid escape sequence", DeprecationWarning)
        from everos.component.tokenizer.jieba_provider import _kana_runs

    assert _kana_runs("列奥纳多・达・芬奇 ｺｰﾋｰ と コーヒー ゝ ー") == [
        "コーヒー",
        "と",
        "コーヒー",
    ]


def test_tokenize_kana_combining_voiced_mark_composes() -> None:
    """A base kana plus a combining voiced mark is the precomposed kana."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("カ\u3099") == tokenizer.tokenize("ガ") == ["ガ"]


def test_tokenize_kana_spacing_voiced_mark_ends_run() -> None:
    """A spacing voiced mark ends a run instead of joining it.

    NFKC expands U+309B / U+309C to a space plus a combining mark, so a
    run containing one would yield tokens with a space inside (``カ゛``
    used to tokenize to ``["カ ", " ゙"]``). The mark now ends the run
    like any other symbol, leaving only the base kana.
    """
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("カ\u309b") == ["カ"]
    assert tokenizer.tokenize("カ\u309c") == ["カ"]
    assert tokenizer.tokenize("カ\u309b") == tokenizer.tokenize("カ")


def test_tokenize_kana_digraph_letters_start_runs() -> None:
    """The kana digraphs U+309F and U+30FF are kana letters.

    NFKC expands them to their constituent kana, so they fold to the
    same tokens as the expanded form, like half-width katakana does.
    """
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("\u309f") == tokenizer.tokenize("より") == ["より"]
    assert tokenizer.tokenize("\u30ff") == tokenizer.tokenize("コト") == ["コト"]


def test_tokenize_chinese_with_nakaguro_is_unchanged() -> None:
    """``・`` in a Chinese transliterated name is not a token.

    The Chinese token stream is exactly jieba's own output: no kana run
    starts, so nothing is appended.
    """
    assert _make_tokenizer().tokenize("列奥纳多・达・芬奇是意大利画家") == [
        "列奥",
        "奥纳多",
        "列奥纳多",
        "芬奇",
        "大利",
        "意大利",
        "画家",
    ]


def test_tokenize_lone_kana_marks_produce_no_tokens() -> None:
    """A lone long-vowel / voiced / iteration mark never starts a run."""
    tokenizer = _make_tokenizer()
    for text in ("ゝ", "ゞ", "ヽ", "ヾ", "ー", "ｰ", "・", "゠", "゛", "゜", "ﾞ", "ﾟ"):
        assert tokenizer.tokenize(text) == []


def test_tokenize_kana_min_length_above_two_excludes_bigrams() -> None:
    """Bigrams honor ``min_token_length``; a floor above 2 excludes them.

    One-character runs are still kept: a caller choosing 3 chooses to
    exclude two-character tokens, including kana bigrams.
    """
    tokenizer = _make_tokenizer(min_token_length=3)
    assert tokenizer.tokenize("カタカナ") == []
    assert tokenizer.tokenize("あ") == ["あ"]


def test_tokenize_kana_single_character_kept_at_default_min_length() -> None:
    """One kana character standing alone is kept, not dropped by the floor.

    At ``min_token_length=1`` jieba already emits the character, so the kana
    pass must not append a second copy.
    """
    assert _make_tokenizer(min_token_length=2).tokenize("あ") == ["あ"]
    assert _make_tokenizer(min_token_length=1).tokenize("あ") == ["あ"]


def test_tokenize_kana_mixed_with_english() -> None:
    """English jieba tokens stay first; kana bigrams are appended."""
    assert _make_tokenizer().tokenize("defense デフェンス") == [
        "defense",
        "デフ",
        "フェ",
        "ェン",
        "ンス",
    ]


def test_tokenize_english_and_chinese_streams_unchanged() -> None:
    """Kana bigrams are append-only, so other scripts stay byte-identical."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("hello world") == ["hello", "world"]
    assert tokenizer.tokenize("HELLO World") == ["hello", "world"]
    assert tokenizer.tokenize("the quick brown fox") == ["quick", "brown", "fox"]
    assert tokenizer.tokenize("a quick b run") == ["quick", "run"]
    assert tokenizer.tokenize("我爱北京天安门") == [
        "北京",
        "天安",
        "天安门",
    ]


def test_tokenize_kana_runs_do_not_cross_non_kana() -> None:
    """A space or a kanji ends a kana run."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("かな カナ") == ["かな", "カナ"]
    assert tokenizer.tokenize("日本語のテストです") == [
        "日本",
        "のテ",
        "テス",
        "スト",
        "トで",
        "です",
    ]


def test_tokenize_repeated_kana_bigram_keeps_each_occurrence() -> None:
    """Overlapping bigrams are not collapsed, so term frequency stays."""
    assert _make_tokenizer().tokenize("あああ") == ["ああ", "ああ"]


def test_tokenize_hangul_two_syllables_is_one_bigram() -> None:
    """A two-syllable Hangul word survives the default length floor."""
    assert build_tokenizer().tokenize("진지") == ["진지"]


def test_tokenize_hangul_three_syllables_are_overlapping_bigrams() -> None:
    """Longer Hangul words are indexed as overlapping character bigrams."""
    assert _make_tokenizer().tokenize("방어선") == ["방어", "어선"]


def test_tokenize_hangul_single_syllable_kept_at_default_min_length() -> None:
    """One Hangul syllable is a whole word, not a dropped jieba fragment.

    At ``min_token_length=1`` jieba already emits the syllable, so the Hangul
    pass must not append a second copy.
    """
    assert _make_tokenizer(min_token_length=2).tokenize("침") == ["침"]
    assert _make_tokenizer(min_token_length=1).tokenize("침") == ["침"]


def test_tokenize_hangul_mixed_with_english() -> None:
    """English jieba tokens stay first; Hangul bigrams are appended."""
    assert _make_tokenizer().tokenize("진지 defense") == ["defense", "진지"]


def test_tokenize_hangul_empty_and_whitespace() -> None:
    """Empty and whitespace-only input still yield no tokens."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("") == []
    assert tokenizer.tokenize(" ") == []
    assert tokenizer.tokenize(" \n\t ") == []


def test_tokenize_hangul_runs_do_not_cross_non_hangul() -> None:
    """A space or punctuation mark ends a Hangul run."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("진 지") == ["진", "지"]
    assert tokenizer.tokenize("진지,방어선") == [
        "진지",
        "방어",
        "어선",
    ]


def test_tokenize_repeated_hangul_bigram_keeps_each_occurrence() -> None:
    """Overlapping bigrams are not collapsed, so term frequency stays."""
    assert _make_tokenizer().tokenize("가가가") == ["가가", "가가"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Собака любит гулять", ["собака", "любит", "гулять"]),
        ("Αθήνα και Πάτρα", ["αθήνα", "και", "πάτρα"]),
        ("שלום עולם", ["שלום", "עולם"]),
        ("مرحبا، بالعالم؟", ["مرحبا", "بالعالم"]),
        # No space after the comma, and the second word has a decomposed hamza.
        ("أمل،ا\u0654مل", ["أمل", "أمل"]),
        ("नमस्ते दुनिया।", ["नमस्ते", "दुनिया"]),
        ("São été", ["são", "été"]),
    ],
)
def test_tokenize_space_delimited_script_keeps_whole_words(
    text: str, expected: list[str]
) -> None:
    """jieba splits these scripts into characters; the words are kept whole.

    Script punctuation (Arabic comma, danda) ends a word, and combining vowel
    signs stay inside it.
    """
    assert _make_tokenizer().tokenize(text) == expected


def test_tokenize_accented_word_is_appended_after_its_ascii_pieces() -> None:
    """The pass is append-only: jieba's own tokens keep their place."""
    assert _make_tokenizer().tokenize("café Müller") == [
        "caf",
        "ller",
        "café",
        "müller",
    ]


def test_tokenize_decomposed_accent_matches_composed() -> None:
    """NFC folds a base letter plus a combining accent to one form."""
    tokenizer = _make_tokenizer()
    assert "café" in tokenizer.tokenize("cafe\u0301")
    assert "café" in tokenizer.tokenize("caf\u00e9")


def test_tokenize_script_words_honor_min_length_and_stopwords() -> None:
    """Whole words are filtered like English ones, unlike lone kana."""
    assert _make_tokenizer().tokenize("я и мир") == ["мир"]
    assert _make_tokenizer(extra_stopwords=frozenset({"мир"})).tokenize("Мир") == []


def test_tokenize_script_words_mixed_with_chinese_and_english() -> None:
    tokens = _make_tokenizer().tokenize("hello 北京 Москва world")
    assert tokens == ["hello", "北京", "world", "москва"]


def test_tokenize_symbols_in_script_blocks_add_no_tokens() -> None:
    """``×`` and ``÷`` sit among the accented letters but are not words."""
    assert _make_tokenizer().tokenize("12×34÷56") == ["12", "34", "56"]


@pytest.mark.parametrize(
    ("text", "min_len", "expected"),
    [
        ("я", 1, ["я"]),
        ("я я", 1, ["я", "я"]),
        # Lowercases to two code points, so it passes the default floor.
        ("\u0130", 2, ["i\u0307"]),
        ("\u0130 \u0130", 2, ["i\u0307", "i\u0307"]),
    ],
)
def test_tokenize_single_letter_word_is_not_counted_twice(
    text: str, min_len: int, expected: list[str]
) -> None:
    """jieba already emits a one-letter word, so the pass adds no second copy."""
    assert _make_tokenizer(min_token_length=min_len).tokenize(text) == expected


def test_tokenize_decomposed_single_letter_is_still_composed() -> None:
    """jieba emits only the pieces of an NFD letter, so the whole is appended."""
    tokens = _make_tokenizer(min_token_length=1).tokenize("e\u0301")
    assert tokens == ["e", "\u0301", "\u00e9"]


def test_tokenize_repeated_script_word_keeps_each_occurrence() -> None:
    """Only copies of jieba's tokens are skipped, so term frequency stays."""
    assert _make_tokenizer().tokenize("мир мир") == ["мир", "мир"]


def test_tokenize_combining_marks_without_a_letter_add_no_tokens() -> None:
    """Marks need a letter or number; Indic vowel signs in a word stay."""
    tokenizer = _make_tokenizer()
    assert tokenizer.tokenize("\u0301\u0301") == []
    assert tokenizer.tokenize("ab \u0301\u0301 cd") == ["ab", "cd"]
    assert tokenizer.tokenize("कि १२") == ["कि", "१२"]
