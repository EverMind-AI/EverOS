"""A device batch is written to the input log, not just /add."""

from __future__ import annotations

from typing import Any

from everos.memory.device import DeviceLine
from everos.service.memory import MemorizeResult
from tests.fakes import make_memory_service


class _Log:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], str]] = []

    async def log_add(self, payload: dict[str, Any], *, request_id: str) -> None:
        self.calls.append((payload, request_id))


async def test_device_add_is_audited_as_normalized_messages() -> None:
    service = make_memory_service()
    log = _Log()
    service._input_log = log  # type: ignore[attr-defined]
    seen: list[dict[str, Any]] = []

    async def fake_add(payload: dict[str, Any], **_: Any) -> MemorizeResult:
        seen.append(payload)
        return MemorizeResult(message_count=1, status="extracted")

    service.add = fake_add  # type: ignore[method-assign]

    result, owners = await service.add_device(
        device_id="dev1",
        session_id="s1",
        app_id="a",
        project_id="p",
        lines=[
            DeviceLine(text="hello", timestamp=1, slot="spk_a"),
            DeviceLine(text="bye", timestamp=2, slot="spk_a"),
        ],
        request_id="r1",
        async_mode=False,
    )

    assert result is not None and result.status == "extracted"
    assert owners == ["dev1@spk_a"]
    ((payload, request_id),) = log.calls
    assert request_id == "r1"
    assert payload["session_id"] == "s1"
    assert [m["sender_id"] for m in payload["messages"]] == [
        "dev1@spk_a",
        "dev1@spk_a",
    ]
    assert seen == [payload]
