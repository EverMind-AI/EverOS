"""Request validation for text that cannot be encoded as UTF-8."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from everos.entrypoints.api.schemas.memorize import MemorizeAddRequest


def _payload(content: str) -> dict[str, object]:
    return {
        "session_id": "s1",
        "messages": [
            {
                "sender_id": "u1",
                "role": "user",
                "timestamp": 1,
                "content": content,
            }
        ],
    }


def test_lone_utf16_surrogate_is_rejected_before_the_input_log() -> None:
    with pytest.raises(ValidationError, match="UTF-8"):
        MemorizeAddRequest.model_validate(_payload("\ud800"))


def test_normal_unicode_is_still_accepted() -> None:
    request = MemorizeAddRequest.model_validate(_payload("正常 text"))
    assert request.messages[0].content == "正常 text"
