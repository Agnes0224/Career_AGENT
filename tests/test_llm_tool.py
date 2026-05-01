import sys
import types

from tools import llm_tool
from tools.llm_tool import _parse_json_object


def test_parse_json_object_extracts_fenced_json_with_trailing_commas():
    content = """```json
    {
      "decision": "fork_and_modify_new_github_project",
      "resume_bullets": ["Built an agent project",],
    }
    ```"""

    parsed = _parse_json_object(content)

    assert parsed == {
        "decision": "fork_and_modify_new_github_project",
        "resume_bullets": ["Built an agent project"],
    }


def test_parse_json_object_extracts_object_from_prose():
    parsed = _parse_json_object('Here is the JSON: {"ok": true, "score": 8} Thanks.')

    assert parsed == {"ok": True, "score": 8}


def test_parse_json_object_unwraps_stringified_json_object():
    parsed = _parse_json_object('"{\\"ok\\": true, \\"score\\": 8}"')

    assert parsed == {"ok": True, "score": 8}


def test_parse_json_object_accepts_single_object_array():
    parsed = _parse_json_object('[{"ok": true}]')

    assert parsed == {"ok": True}


def test_call_qwen_json_schema_success(monkeypatch):
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"ok": true}'))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(llm_tool, "QWEN_ENABLED", True)
    monkeypatch.setattr(llm_tool, "DASHSCOPE_API_KEY", "test-key")

    result = llm_tool.call_qwen_json(
        "task",
        "Return JSON.",
        {},
        response_format={"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {}}},
    )

    assert result.ok is True
    assert result.data == {"ok": True}
    assert result.response_format == "json_schema"
    assert calls[0]["response_format"]["type"] == "json_schema"


def test_call_qwen_json_schema_rejected_retries_json_object(monkeypatch):
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("unsupported response_format json_schema")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(content='{"ok": true}'))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    monkeypatch.setattr(llm_tool, "QWEN_ENABLED", True)
    monkeypatch.setattr(llm_tool, "DASHSCOPE_API_KEY", "test-key")

    result = llm_tool.call_qwen_json(
        "task",
        "Return JSON.",
        {},
        response_format={"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {}}},
    )

    assert result.ok is True
    assert result.response_format == "json_object"
    assert [call["response_format"]["type"] for call in calls] == ["json_schema", "json_object"]
