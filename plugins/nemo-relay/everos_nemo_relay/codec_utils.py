# SPDX-License-Identifier: Apache-2.0

"""Provider-agnostic LLM request extraction & Prompt-Cache-safe memory injection.

Supports both NeMo Relay's normalized ``AnnotatedLlmRequest`` dictionaries (used by
OpenAI Chat Completions, OpenAI Responses, Anthropic Messages, and Gemini codecs) and
raw provider JSON fallback when no codec is attached.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .formatting import has_memory_block, strip_memory_blocks


def _is_tool_result(item: Any) -> bool:
    """Whether a content part is tool output that the provider carries in a ``user`` message."""
    return isinstance(item, dict) and (
        item.get("type") == "tool_result"  # Anthropic Messages
        or "functionResponse" in item  # Gemini generateContent
        or "function_response" in item
    )


def _only_tool_results(content: Any) -> bool:
    return isinstance(content, list) and bool(content) and all(map(_is_tool_result, content))


def extract_text_from_content(content: Any) -> str:
    """Flatten string or normalized multimodal content parts into plain text.

    Tool results are left out: nobody in the conversation wrote them.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if _is_tool_result(item):
                continue
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    return ""


def extract_last_user_query(
    request: dict[str, Any],
    annotated: dict[str, Any] | None,
) -> str:
    """Extract the clean latest user message from an annotated or raw LLM request."""
    if isinstance(annotated, dict):
        messages = annotated.get("messages")
        if isinstance(messages, list):
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    text = strip_memory_blocks(extract_text_from_content(msg.get("content")))
                    if text:
                        return text

    content = request.get("content") if isinstance(request, dict) else None
    if not isinstance(content, dict):
        return ""

    # OpenAI Chat Completions / Anthropic Messages
    for key in ("messages", "input"):
        items = content.get(key)
        if isinstance(items, list):
            for msg in reversed(items):
                if isinstance(msg, dict) and msg.get("role") == "user":
                    text = strip_memory_blocks(extract_text_from_content(msg.get("content")))
                    if text:
                        return text
        elif key == "input" and isinstance(items, str):
            text = strip_memory_blocks(items)
            if text:
                return text

    # Gemini generateContent
    contents = content.get("contents")
    if isinstance(contents, list):
        for item in reversed(contents):
            if isinstance(item, dict) and item.get("role", "user") == "user":
                text = strip_memory_blocks(extract_text_from_content(item.get("parts")))
                if text:
                    return text

    return ""


def inject_memory_into_request(
    request: dict[str, Any],
    annotated: dict[str, Any] | None,
    memory_block: str,
    *,
    position: str = "before_last_user",
) -> tuple[dict[str, Any], dict[str, Any] | None, bool]:
    """Inject ``memory_block`` into either ``annotated`` (preferred) or raw ``request``.

    When ``position == "before_last_user"`` (the default), memory is prepended to the
    latest user message so static system-prompt prefixes remain cache-eligible for
    Anthropic/OpenAI prompt caching and NeMo Relay's adaptive cache planner. A user
    message that only returns tool results does not count as one.
    """
    if isinstance(annotated, dict):
        updated_ann = deepcopy(annotated)
        if _inject_annotated(updated_ann, memory_block, position=position):
            return deepcopy(request), updated_ann, True
        return deepcopy(request), annotated, False

    updated_req = deepcopy(request)
    if _inject_raw(updated_req, memory_block, position=position):
        return updated_req, None, True
    return deepcopy(request), None, False


def _is_user_turn(msg: Any) -> bool:
    """Whether ``msg`` is a user message that holds more than tool results."""
    return (
        isinstance(msg, dict)
        and msg.get("role") == "user"
        and not _only_tool_results(msg.get("content"))
    )


def _prepend_to_message_content(content: Any, memory_block: str) -> tuple[Any, bool]:
    if isinstance(content, str):
        if has_memory_block(content):
            return content, False
        return f"{memory_block}\n\n{content}", True
    if isinstance(content, list):
        existing = extract_text_from_content(content)
        if has_memory_block(existing):
            return content, False
        return _insert_after_tool_results(content, {"type": "text", "text": memory_block}), True
    return content, False


def _insert_after_tool_results(parts: list[Any], part: dict[str, Any]) -> list[Any]:
    """Put ``part`` first, but behind tool results: Anthropic wants those before any text."""
    start = max((i + 1 for i, item in enumerate(parts) if _is_tool_result(item)), default=0)
    return [*parts[:start], part, *parts[start:]]


def _append_to_instructions(instructions: Any, memory_block: str) -> tuple[Any, bool]:
    if instructions is None:
        return memory_block, True
    if isinstance(instructions, str):
        if has_memory_block(instructions):
            return instructions, False
        return f"{instructions}\n\n{memory_block}", True
    if isinstance(instructions, list):
        existing = extract_text_from_content(instructions)
        if has_memory_block(existing):
            return instructions, False
        return [*instructions, {"type": "text", "text": memory_block}], True
    return instructions, False


def _inject_annotated(annotated: dict[str, Any], memory_block: str, *, position: str) -> bool:
    messages = annotated.get("messages")

    if position == "instructions":
        # Anthropic / OpenAI Responses use top-level `instructions`; OpenAI Chat uses a
        # `system` message inside `messages`.
        api = (annotated.get("api_specific") or {}).get("api")
        if "instructions" in annotated and (
            annotated.get("instructions") is not None or api in ("anthropic", "openai_responses")
        ):
            updated, changed = _append_to_instructions(annotated.get("instructions"), memory_block)
            if changed:
                annotated["instructions"] = updated
            return changed
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
                    existing = extract_text_from_content(msg.get("content"))
                    if has_memory_block(existing):
                        return False
                    if isinstance(msg.get("content"), str):
                        msg["content"] = f"{msg['content']}\n\n{memory_block}"
                        return True
                    if isinstance(msg.get("content"), list):
                        msg["content"] = [*msg["content"], {"type": "text", "text": memory_block}]
                        return True
            messages.insert(0, {"role": "system", "content": memory_block})
            return True
        return False

    # Default: Prompt-Cache-safe injection right on the latest user turn.
    if isinstance(messages, list):
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if _is_user_turn(msg):
                updated, changed = _prepend_to_message_content(msg.get("content"), memory_block)
                if changed:
                    msg["content"] = updated
                return changed
    return False


def _inject_raw(request: dict[str, Any], memory_block: str, *, position: str) -> bool:
    content = request.get("content")
    if not isinstance(content, dict):
        return False

    # OpenAI Chat Completions or Anthropic Messages
    if isinstance(content.get("messages"), list):
        messages = content["messages"]
        if position == "instructions":
            if "system" in content:
                updated, changed = _append_to_instructions(content.get("system"), memory_block)
                if changed:
                    content["system"] = updated
                return changed
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
                    existing = extract_text_from_content(msg.get("content"))
                    if has_memory_block(existing):
                        return False
                    if isinstance(msg.get("content"), str):
                        msg["content"] = f"{msg['content']}\n\n{memory_block}"
                        return True
            messages.insert(0, {"role": "system", "content": memory_block})
            return True

        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            if _is_user_turn(msg):
                updated, changed = _prepend_to_message_content(msg.get("content"), memory_block)
                if changed:
                    msg["content"] = updated
                return changed
        return False

    # OpenAI Responses API
    if "input" in content:
        if position == "instructions":
            updated, changed = _append_to_instructions(content.get("instructions"), memory_block)
            if changed:
                content["instructions"] = updated
            return changed
        inp = content["input"]
        if isinstance(inp, str):
            if has_memory_block(inp):
                return False
            content["input"] = f"{memory_block}\n\n{inp}"
            return True
        if isinstance(inp, list):
            for idx in range(len(inp) - 1, -1, -1):
                item = inp[idx]
                if _is_user_turn(item):
                    updated, changed = _prepend_to_message_content(
                        item.get("content"), memory_block
                    )
                    if changed:
                        item["content"] = updated
                    return changed
        return False

    # Gemini generateContent
    if isinstance(content.get("contents"), list):
        contents = content["contents"]
        for idx in range(len(contents) - 1, -1, -1):
            item = contents[idx]
            if isinstance(item, dict) and item.get("role", "user") == "user":
                parts = item.get("parts")
                if _only_tool_results(parts):
                    continue
                if isinstance(parts, list):
                    if has_memory_block(extract_text_from_content(parts)):
                        return False
                    item["parts"] = _insert_after_tool_results(parts, {"text": memory_block})
                    return True
        return False

    return False


def extract_assistant_text_from_response(response: Any) -> str:
    """Extract plain assistant text from a completed LLM response payload."""
    if isinstance(response, str):
        return strip_memory_blocks(response)
    if not isinstance(response, dict):
        return ""

    # OpenAI Chat Completions
    choices = response.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict):
                text = strip_memory_blocks(extract_text_from_content(msg.get("content")))
                if text:
                    return text
            if isinstance(first.get("text"), str):
                text = strip_memory_blocks(first["text"])
                if text:
                    return text

    # OpenAI Responses API
    output_text = response.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return strip_memory_blocks(output_text)
    output = response.get("output")
    if isinstance(output, list):
        chunks: list[str] = []
        for item in output:
            if isinstance(item, dict) and item.get("role", "assistant") == "assistant":
                t = extract_text_from_content(item.get("content"))
                if t:
                    chunks.append(t)
        if chunks:
            return strip_memory_blocks("\n".join(chunks))

    # Anthropic Messages API
    content = response.get("content")
    if isinstance(content, list):
        text = strip_memory_blocks(extract_text_from_content(content))
        if text:
            return text
    elif isinstance(content, str):
        text = strip_memory_blocks(content)
        if text:
            return text

    # Gemini generateContent
    candidates = response.get("candidates")
    if isinstance(candidates, list) and candidates:
        first = candidates[0]
        if isinstance(first, dict):
            cand_content = first.get("content")
            if isinstance(cand_content, dict):
                text = strip_memory_blocks(extract_text_from_content(cand_content.get("parts")))
                if text:
                    return text

    return ""
