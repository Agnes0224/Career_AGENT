"""Qwen JSON helpers using DashScope's OpenAI-compatible API."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from core.config import (
    DASHSCOPE_API_KEY,
    QWEN_BASE_URL,
    QWEN_ENABLED,
    QWEN_MODEL,
    QWEN_TEMPERATURE,
    QWEN_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    raw: str | None = None
    model: str = QWEN_MODEL
    response_format: str | None = None


def qwen_status() -> dict[str, Any]:
    """Return runtime-visible Qwen status without exposing credentials."""
    return {
        "enabled": QWEN_ENABLED,
        "available": QWEN_ENABLED and bool(DASHSCOPE_API_KEY),
        "model": QWEN_MODEL,
        "base_url": QWEN_BASE_URL,
    }


def call_qwen_json(
    task: str,
    system_prompt: str,
    payload: dict[str, Any],
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
) -> LLMResult:
    """Call Qwen and parse a JSON object response.

    Agent code treats unsuccessful results as soft failures and falls back to
    deterministic behavior.
    """
    if not QWEN_ENABLED:
        return LLMResult(ok=False, error="Qwen disabled or DASHSCOPE_API_KEY is not set.")

    try:
        from openai import OpenAI
    except ImportError as exc:
        return LLMResult(ok=False, error=f"OpenAI SDK is not installed: {exc}")

    messages = [
        {
            "role": "system",
            "content": (
                system_prompt
                + "\nReturn only one concise valid JSON object. Do not use markdown, code fences, or prose."
            ),
        },
        {
            "role": "user",
            "content": json.dumps({"task": task, "payload": payload}, ensure_ascii=True),
        },
    ]

    try:
        client = OpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=QWEN_BASE_URL,
            timeout=QWEN_TIMEOUT_SECONDS,
        )
        requested_format = response_format or {"type": "json_object"}
        request_args = {
            "model": QWEN_MODEL,
            "messages": messages,
            "temperature": QWEN_TEMPERATURE,
            "response_format": requested_format,
        }
        if max_tokens is not None:
            request_args["max_tokens"] = max_tokens
        try:
            completion = client.chat.completions.create(**request_args)
        except Exception as exc:
            if requested_format.get("type") != "json_schema":
                raise
            logger.warning(
                "Qwen json_schema response_format rejected for %s, retrying with json_object: %s",
                task,
                exc,
            )
            request_args["response_format"] = {"type": "json_object"}
            completion = client.chat.completions.create(**request_args)
        content = completion.choices[0].message.content or ""
    except Exception as exc:  # pragma: no cover - exact SDK exceptions vary.
        logger.warning("Qwen call failed for %s: %s", task, exc)
        return LLMResult(ok=False, error=f"Qwen call failed: {exc}")

    parsed = _parse_json_object(content)
    if parsed is None:
        raw_preview = content.strip().replace("\n", " ")[:200]
        logger.warning("Qwen returned invalid JSON for %s. Raw preview: %s", task, raw_preview)
        return LLMResult(ok=False, error="Qwen returned invalid JSON.", raw=content)
    return LLMResult(
        ok=True,
        data=parsed,
        raw=content,
        response_format=request_args["response_format"].get("type"),
    )


def _parse_json_object(content: str) -> dict[str, Any] | None:
    text = content.strip().lstrip("\ufeff")
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()

    candidates = [text]
    object_candidate = _extract_first_json_object(text)
    if object_candidate and object_candidate not in candidates:
        candidates.append(object_candidate)

    for candidate in candidates:
        parsed = _loads_json(candidate)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, str):
            reparsed = _loads_json(parsed)
            if isinstance(reparsed, dict):
                return reparsed
        if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
            return parsed[0]
    return None


def _loads_json(text: str) -> Any | None:
    cleaned = _remove_trailing_commas(text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        try:
            parsed, _ = decoder.raw_decode(cleaned)
            return parsed
        except json.JSONDecodeError:
            return None


def _remove_trailing_commas(text: str) -> str:
    previous = None
    current = text
    while previous != current:
        previous = current
        current = re.sub(r",\s*([}\]])", r"\1", current)
    return current


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
