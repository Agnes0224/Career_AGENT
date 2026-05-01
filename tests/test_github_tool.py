import base64

import pytest

from tools import github_tool


class DummyResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def test_search_repositories_uses_github_api(monkeypatch):
    calls = {}

    def fake_get(url, params=None, timeout=None):
        calls["url"] = url
        calls["params"] = params
        return DummyResponse(200, {"items": [{"name": "repo", "html_url": "https://github.com/a/repo"}]})

    monkeypatch.setattr(github_tool._SESSION, "get", fake_get)
    repos = github_tool.search_repositories("langgraph", per_page=3)
    assert repos[0]["name"] == "repo"
    assert calls["params"]["per_page"] == 3


def test_sanitize_github_query_removes_boolean_operators():
    query = (
        'LangGraph AND RAG OR "AI agent" NOT course AND tutorial OR homework '
        "in:readme language:Python"
    )

    sanitized = github_tool.sanitize_github_query(query)

    assert sanitized == 'LangGraph RAG "AI agent" course tutorial homework in:readme language:Python'
    assert " AND " not in f" {sanitized} "
    assert " OR " not in f" {sanitized} "
    assert " NOT " not in f" {sanitized} "


def test_search_repositories_sanitizes_query_before_request(monkeypatch):
    calls = {}

    def fake_get(url, params=None, timeout=None):
        calls["params"] = params
        return DummyResponse(200, {"items": []})

    monkeypatch.setattr(github_tool._SESSION, "get", fake_get)

    github_tool.search_repositories("langgraph AND rag OR agent NOT course")

    assert calls["params"]["q"] == "langgraph rag agent course"


def test_fetch_readme_decodes_base64(monkeypatch):
    encoded = base64.b64encode(b"# Hello").decode("ascii")

    def fake_get(url, timeout=None):
        return DummyResponse(200, {"encoding": "base64", "content": encoded})

    monkeypatch.setattr(github_tool._SESSION, "get", fake_get)
    assert github_tool.fetch_readme("a", "b") == "# Hello"


def test_search_repositories_wraps_ssl_errors(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        raise github_tool.requests.exceptions.SSLError("EOF occurred in violation of protocol")

    monkeypatch.setattr(github_tool._SESSION, "get", fake_get)

    with pytest.raises(github_tool.GitHubAPIError) as exc_info:
        github_tool.search_repositories("langgraph")

    exc = exc_info.value
    assert "GitHub search request failed" in str(exc)


