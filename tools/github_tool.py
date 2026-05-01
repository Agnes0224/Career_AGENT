"""GitHub REST API integration for repository search and README fetching."""

from __future__ import annotations

import base64
import re
import ssl
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core.config import GITHUB_API_BASE, GITHUB_TIMEOUT_SECONDS, GITHUB_TOKEN


class GitHubAPIError(RuntimeError):
    """Raised when GitHub API access fails in a user-visible way."""


BOOLEAN_OPERATORS = {"AND", "OR", "NOT"}


def sanitize_github_query(query: str) -> str:
    """Normalize user/LLM search text so GitHub Search accepts it."""
    tokens = re.findall(r'"[^"]*"|\S+', str(query))
    sanitized: list[str] = []
    for token in tokens:
        cleaned = token.strip().strip("()")
        if not cleaned:
            continue
        is_quoted = cleaned.startswith('"') and cleaned.endswith('"')
        if not is_quoted and cleaned.upper() in BOOLEAN_OPERATORS:
            continue
        sanitized.append(cleaned)
    return " ".join(sanitized)


class _TLS12Adapter(HTTPAdapter):
    """HTTPS adapter that keeps GitHub requests on a conservative TLS profile."""

    @staticmethod
    def _ssl_context() -> ssl.SSLContext:
        context = ssl.create_default_context()
        if hasattr(context, "minimum_version"):
            context.minimum_version = ssl.TLSVersion.TLSv1_2
        if hasattr(context, "maximum_version"):
            context.maximum_version = ssl.TLSVersion.TLSv1_2
        return context

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        pool_kwargs["ssl_context"] = self._ssl_context()
        return super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        proxy_kwargs["ssl_context"] = self._ssl_context()
        return super().proxy_manager_for(proxy, **proxy_kwargs)


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "career-agent",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


def _build_session() -> requests.Session:
    """Create a reusable session with retries and a conservative TLS profile."""
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = _TLS12Adapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(_headers())
    return session


_SESSION = _build_session()


def search_repositories(query: str, per_page: int = 8) -> list[dict[str, Any]]:
    """Search public GitHub repositories using the REST API."""
    url = f"{GITHUB_API_BASE}/search/repositories"
    sanitized_query = sanitize_github_query(query)
    params = {"q": sanitized_query, "sort": "updated", "order": "desc", "per_page": per_page}
    try:
        response = _SESSION.get(url, params=params, timeout=GITHUB_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise GitHubAPIError(f"GitHub search request failed: {exc}") from exc
    if response.status_code >= 400:
        raise GitHubAPIError(f"GitHub search failed ({response.status_code}): {response.text[:300]}")
    return response.json().get("items", [])


def fetch_readme(owner: str, repo: str) -> str:
    """Fetch README content when available; return an empty string for missing READMEs."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/readme"
    try:
        response = _SESSION.get(url, timeout=GITHUB_TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise GitHubAPIError(f"GitHub README fetch request failed for {owner}/{repo}: {exc}") from exc
    if response.status_code == 404:
        return ""
    if response.status_code >= 400:
        raise GitHubAPIError(f"GitHub README fetch failed ({response.status_code}): {response.text[:300]}")
    payload = response.json()
    content = payload.get("content", "")
    if payload.get("encoding") == "base64":
        return base64.b64decode(content).decode("utf-8", errors="replace")
    return content


def repo_to_project(repo: dict[str, Any], include_readme: bool = True) -> dict:
    """Normalize GitHub API repository JSON into the internal project shape."""
    owner = repo.get("owner", {}).get("login", "")
    name = repo.get("name", "")
    readme = ""
    if include_readme and owner and name:
        readme = fetch_readme(owner, name)
    return {
        "id": repo.get("id"),
        "name": name,
        "full_name": repo.get("full_name"),
        "owner": owner,
        "html_url": repo.get("html_url"),
        "description": repo.get("description") or "",
        "topics": repo.get("topics") or [],
        "language": repo.get("language"),
        "stargazers_count": repo.get("stargazers_count") or 0,
        "forks_count": repo.get("forks_count") or 0,
        "open_issues_count": repo.get("open_issues_count") or 0,
        "updated_at": repo.get("updated_at"),
        "created_at": repo.get("created_at"),
        "has_readme": bool(readme),
        "readme": readme,
    }


def search_projects(queries: list[str], per_query: int = 6, include_readme: bool = True) -> list[dict]:
    """Run multiple GitHub queries, de-duplicate repositories, and fetch metadata."""
    projects: list[dict] = []
    seen: set[str] = set()
    for query in queries:
        sanitized_query = sanitize_github_query(query)
        if not sanitized_query:
            continue
        for repo in search_repositories(sanitized_query, per_page=per_query):
            url = repo.get("html_url")
            if not url or url in seen:
                continue
            seen.add(url)
            projects.append(repo_to_project(repo, include_readme=include_readme))
    return projects
