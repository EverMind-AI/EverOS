"""The one exception :class:`OpenAIProvider` raises when a chat call fails.

The everalgo ``LLMClient`` contract leaves the implementation's exception type
to the host (``llm-contract.md`` §2.5): operators let it propagate unchanged,
so the host recognises its own type. ``reason`` tells the host *why* the call
failed, which is what decides whether retrying the operator is worth it.
"""

from __future__ import annotations

__all__ = ["LLMCallError", "LLMCallFailureReason"]

from typing import Literal

from everos.core.errors import LLMServiceError, UpstreamErrorDetail

LLMCallFailureReason = Literal[
    "refusal", "cut_short", "no_content", "invalid_reply", "transport"
]


class LLMCallError(LLMServiceError):
    """A chat call failed; ``reason`` says how.

    Subclasses :class:`~everos.core.errors.LLMServiceError` so the API layer's
    existing error-to-status mapping covers it unchanged.

    Reasons:
        ``refusal``: the upstream flagged a refusal (contract §3.4).
        ``cut_short``: the upstream reported ``content_filter``, or reported
            ``length`` on every attempt ``truncated_reply_retries`` allowed
            (contract §3.5).
        ``no_content``: the upstream answered without content.
        ``invalid_reply``: no reply validated against ``response_format``
            within the attempt budget (contract §7.1).
        ``transport``: the SDK request failed, or the upstream kept answering
            with no choice or an aborted generation.

    Args:
        message: Human-readable detail; never carries request content.
        reason: Failure category the host branches on.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: LLMCallFailureReason,
        upstream: UpstreamErrorDetail | None = None,
    ) -> None:
        super().__init__(message, upstream=upstream)
        self.reason: LLMCallFailureReason = reason
