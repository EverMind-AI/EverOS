# SPDX-License-Identifier: Apache-2.0

"""Unit tests for memory formatting, echo stripping, and multi-provider request injection."""

from __future__ import annotations

import pytest

from everos_nemo_relay.codec_utils import (
    extract_assistant_text_from_response,
    extract_last_user_query,
    inject_memory_into_request,
)
from everos_nemo_relay.formatting import format_memory_block, strip_memory_blocks


def test_format_memory_block_respects_budget_and_handles_empty() -> None:
    assert format_memory_block({"episodes": []}) is None

    block = format_memory_block(
        {
            "profiles": [
                {
                    "id": "alice",
                    "user_id": "alice",
                    "profile_data": {
                        "summary": "Prefers concise answers and 22C cabin temp.",
                        "explicit_info": [
                            {"category": "diet", "description": "Is vegetarian."},
                            "Lives in Bern.",
                        ],
                        "implicit_traits": [
                            {"trait": "planner", "description": "Books trips early."}
                        ],
                    },
                }
            ],
            "episodes": [
                {
                    "timestamp": "2026-12-20T09:00:00Z",
                    "subject": "Cabin settings",
                    "summary": "Set cabin temperature to 22 degrees Celsius.",
                }
            ],
        },
        max_chars=500,
    )
    assert block is not None
    assert block.startswith("<everos-memory>")
    assert block.endswith("</everos-memory>")
    assert "User profile:\nPrefers concise answers" in block
    assert "- diet: Is vegetarian.\n- Lives in Bern.\n- planner: Books trips early." in block
    assert "[2026-12-20] Cabin settings:" in block
    assert len(block) <= 500


def test_strip_memory_blocks_prevents_echo_loops() -> None:
    injected = "<everos-memory>\nRelevant memories:\n- Likes 22C\n</everos-memory>\n\nWhat temp?"
    assert strip_memory_blocks(injected) == "What temp?"


def test_annotated_before_last_user_preserves_system_prefix_for_prompt_cache() -> None:
    req = {"content": {"model": "claude-sonnet-4-5"}, "headers": {}}
    annotated = {
        "instructions": "You are a coding assistant.",
        "api_specific": {"api": "anthropic"},
        "messages": [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "What cabin temp do I prefer?"},
        ],
    }
    assert extract_last_user_query(req, annotated) == "What cabin temp do I prefer?"

    block = "<everos-memory>\n- Prefers 22C\n</everos-memory>"
    _new_req, new_ann, changed = inject_memory_into_request(
        req, annotated, block, position="before_last_user"
    )
    assert changed is True
    assert new_ann is not None
    # Static instructions remain untouched -> prompt cache prefix preserved
    assert new_ann["instructions"] == "You are a coding assistant."
    assert new_ann["messages"][0]["content"] == "First question"
    assert new_ann["messages"][-1]["content"].startswith(block)
    assert new_ann["messages"][-1]["content"].endswith("What cabin temp do I prefer?")

    # Re-running injection is idempotent (no duplicate block)
    _req2, _ann2, changed2 = inject_memory_into_request(
        req, new_ann, block, position="before_last_user"
    )
    assert changed2 is False


def test_annotated_instructions_mode_updates_anthropic_instructions() -> None:
    req = {"content": {}, "headers": {}}
    annotated = {
        "instructions": "Base system prompt.",
        "api_specific": {"api": "anthropic"},
        "messages": [{"role": "user", "content": "Hello there"}],
    }
    block = "<everos-memory>\n- Fact A\n</everos-memory>"
    _new_req, new_ann, changed = inject_memory_into_request(
        req, annotated, block, position="instructions"
    )
    assert changed is True
    assert new_ann is not None
    assert new_ann["instructions"] == f"Base system prompt.\n\n{block}"
    assert new_ann["messages"][0]["content"] == "Hello there"


def test_raw_fallback_supports_openai_responses_and_gemini() -> None:
    block = "<everos-memory>\n- Prefers Rust\n</everos-memory>"

    responses_req = {
        "content": {
            "model": "gpt-5",
            "instructions": "Be direct.",
            "input": [{"role": "user", "content": "Which language?"}],
        },
        "headers": {},
    }
    assert extract_last_user_query(responses_req, None) == "Which language?"
    out_req, out_ann, changed = inject_memory_into_request(responses_req, None, block)
    assert changed is True and out_ann is None
    assert out_req["content"]["input"][0]["content"].startswith(block)

    gemini_req = {
        "content": {"contents": [{"role": "user", "parts": [{"text": "Which language?"}]}]},
        "headers": {},
    }
    assert extract_last_user_query(gemini_req, None) == "Which language?"
    g_out, _, g_changed = inject_memory_into_request(gemini_req, None, block)
    assert g_changed is True
    assert g_out["content"]["contents"][0]["parts"][0]["text"] == block


def test_extract_assistant_text_across_providers() -> None:
    assert (
        extract_assistant_text_from_response(
            {"choices": [{"message": {"role": "assistant", "content": "22C"}}]}
        )
        == "22C"
    )
    assert (
        extract_assistant_text_from_response(
            {"content": [{"type": "text", "text": "Anthropic reply"}]}
        )
        == "Anthropic reply"
    )
    assert (
        extract_assistant_text_from_response(
            {"output": [{"role": "assistant", "content": [{"type": "output_text", "text": "Resp"}]}]}
        )
        == "Resp"
    )
    assert (
        extract_assistant_text_from_response(
            {"candidates": [{"content": {"parts": [{"text": "Gemini reply"}]}}]}
        )
        == "Gemini reply"
    )


_QUESTION = {"role": "user", "content": "What does config.py do?"}
_TOOL_CALL = {
    "role": "assistant",
    "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}],
}
_TOOL_RESULT = {"type": "tool_result", "tool_use_id": "t1", "content": "PORT = 8000"}
_BLOCK = "<everos-memory>\nPrefers short answers\n</everos-memory>"


@pytest.mark.parametrize("annotated", [True, False])
def test_anthropic_tool_result_is_not_the_user_message(annotated: bool) -> None:
    body = {
        "messages": [
            _QUESTION,
            _TOOL_CALL,
            {"role": "user", "content": [_TOOL_RESULT]},
        ]
    }
    request = {"content": {} if annotated else body}
    ann = body if annotated else None

    assert extract_last_user_query(request, ann) == "What does config.py do?"

    new_req, new_ann, changed = inject_memory_into_request(request, ann, _BLOCK)
    assert changed is True
    messages = (new_ann if annotated else new_req["content"])["messages"]
    assert messages[0]["content"] == f"{_BLOCK}\n\nWhat does config.py do?"
    assert messages[1:] == body["messages"][1:]


def test_text_next_to_an_anthropic_tool_result_is_the_user_message() -> None:
    follow_up = {"type": "text", "text": "Now check the tests"}
    ann = {
        "messages": [
            _QUESTION,
            _TOOL_CALL,
            {"role": "user", "content": [_TOOL_RESULT, follow_up]},
        ]
    }

    assert extract_last_user_query({}, ann) == "Now check the tests"

    _, new_ann, changed = inject_memory_into_request({}, ann, _BLOCK)
    assert changed is True
    assert new_ann is not None
    assert new_ann["messages"][0] == _QUESTION
    assert new_ann["messages"][-1]["content"] == [
        _TOOL_RESULT,
        {"type": "text", "text": _BLOCK},
        follow_up,
    ]


def test_raw_gemini_function_response_turn_is_left_alone() -> None:
    contents = [
        {"role": "user", "parts": [{"text": "What does config.py do?"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "read", "args": {}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "read", "response": {}}}]},
    ]

    new_req, _, changed = inject_memory_into_request(
        {"content": {"contents": contents}}, None, _BLOCK
    )
    assert changed is True
    new_contents = new_req["content"]["contents"]
    assert new_contents[0]["parts"] == [{"text": _BLOCK}, {"text": "What does config.py do?"}]
    assert new_contents[1:] == contents[1:]
