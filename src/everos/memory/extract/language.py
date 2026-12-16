"""The language a memcell's episode is written in, decided before it is written.

everalgo's ``LanguageDetector`` names the language of the cell's chat messages
in one short call on the ``language`` task's model. The pipeline asks once per
memcell, before the episode extraction and outside its retries, so a retried
extraction neither asks again nor lands in another language. The episode is
written in the answer, which is then pinned on the episode and on
``EpisodeExtracted``, so the summary, the atomic facts and the profile follow
it.

Never raises: a cell without chat text gives ``None``. A failed call falls
back to a clear Chinese/Japanese source script, and otherwise leaves the
language to the episode model as before. An English answer against a clear
CJK source is replaced by that source script.
"""

from __future__ import annotations

__all__ = ["decide_output_language"]

import re
from typing import TYPE_CHECKING

from everalgo.types import ChatMessage
from everalgo.user_memory import OutputLanguage

from everos.core.observability.logging import get_logger
from everos.core.observability.tracing import memory_span
from everos.core.utils.language import detect_output_language

if TYPE_CHECKING:
    from everalgo.types import MemCell
    from everalgo.user_memory import LanguageDetector

logger = get_logger(__name__)

_IDENTIFIER_PATTERNS = (
    re.compile(r"https?://\S+"),
    re.compile(r"[A-Za-z]:[\\/][^\s]+"),
    re.compile(r"(?<![A-Za-z0-9])/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+(?![A-Za-z0-9_])"),
    re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z][A-Za-z0-9_-]*(?![A-Za-z0-9_])"
    ),
    re.compile(r"(?<![A-Za-z0-9_])[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+(?![A-Za-z0-9_])"),
)
_KANA_RANGES = ((0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F))
_HAN_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))


def _source_cjk_language(cell: MemCell) -> str | None:
    r"""A clear Chinese/Japanese source, independent of the model's judgment.

    Paths, URLs and code identifiers are not natural-language evidence: a
    Chinese note can carry ``C:\...\config.toml`` and ``timeout_seconds``
    without becoming mostly Latin. A proper name in an English sentence must
    not flip that sentence to Chinese either, so the remaining CJK letters
    must be a majority of all letters, not merely cross the detector's lower
    threshold.
    """
    text = "\n".join(
        content
        for item in cell.items
        if isinstance(item, ChatMessage)
        and isinstance((content := getattr(item, "content", None)), str)
        and content.strip()
    )
    cleaned = text
    for pattern in _IDENTIFIER_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    detected = detect_output_language(cleaned)
    if detected not in {"Chinese", "Japanese"}:
        return None
    letters = [char for char in cleaned if char.isalpha()]
    cjk = sum(
        any(low <= ord(char) <= high for low, high in (*_HAN_RANGES, *_KANA_RANGES))
        for char in letters
    )
    return detected if letters and cjk * 2 > len(letters) else None


async def decide_output_language(
    detector: LanguageDetector, cell: MemCell, *, memcell_id: str
) -> OutputLanguage | None:
    """The language ``cell``'s episode is written in; ``None`` leaves it to the model.

    Args:
        detector: Names the language of the cell's chat messages.
        cell: The memcell about to be extracted.
        memcell_id: The cell's id, for the log lines.

    Returns:
        Chinese, Japanese or English (any other language comes back as
        English); ``None`` when no chat message has text (no call is made).
        A failed call falls back to the source language when its script is
        clearly Chinese or Japanese, so an English model answer cannot flip a
        Chinese conversation. Other source scripts keep the old undecided
        behavior.
    """
    source_cjk = _source_cjk_language(cell)
    with memory_span(
        "everos.extract.language",
        observation_type="generation",
        metadata={"memcell_id": memcell_id},
    ):
        try:
            language = await detector.adetect(cell.items)
        except Exception as exc:
            # Undecided is the state every episode was written in before this
            # call existed, so no failure of it may fail the write.
            if source_cjk is not None:
                logger.warning(
                    "episode_language_guardrail",
                    memcell_id=memcell_id,
                    reason="failed",
                    source_language=source_cjk,
                    error_type=type(exc).__name__,
                    error=str(exc)[:200],
                )
                return OutputLanguage(source_cjk)
            logger.warning(
                "episode_language_undecided",
                memcell_id=memcell_id,
                reason="failed",
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
            return None
    if language is None:
        logger.info(
            "episode_language_undecided", memcell_id=memcell_id, reason="no_chat"
        )
        return None
    if source_cjk is not None and language.value == "English":
        logger.warning(
            "episode_language_guardrail",
            memcell_id=memcell_id,
            reason="script_majority",
            detector_language=language.value,
            source_language=source_cjk,
        )
        return OutputLanguage(source_cjk)
    logger.info(
        "episode_language_decided", memcell_id=memcell_id, language=language.value
    )
    return language
