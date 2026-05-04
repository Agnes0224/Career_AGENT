"""Deterministic skill canonicalization for role and resume signals."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any


def normalize_skill_label(text: Any) -> str:
    """Return a stable lowercase key for skill label matching."""
    if isinstance(text, dict):
        text = text.get("canonical_skill") or text.get("display_name") or text.get("name") or text.get("skill") or ""
    lowered = str(text or "").lower().strip()
    lowered = lowered.replace("&", " and ")
    lowered = re.sub(r"[(){}\[\],;:/\\|_-]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


_CANONICAL_SKILLS: list[dict[str, Any]] = [
    {
        "canonical_skill": "RAG",
        "display_name": "RAG",
        "aliases": [
            "rag",
            "retrieval augmented generation",
            "retrieval-augmented generation",
            "retrieval augmentation",
            "检索增强生成",
            "检索增强",
            "向量检索增强",
        ],
        "category": "agent_retrieval",
        "query_terms": ["RAG", '"retrieval augmented generation"', "vector search"],
    },
    {
        "canonical_skill": "LLM",
        "display_name": "LLM",
        "aliases": ["llm", "llms", "large language model", "large language models", "大语言模型"],
        "category": "foundation_model",
        "query_terms": ["LLM", '"large language model"'],
    },
    {
        "canonical_skill": "AI Agent",
        "display_name": "AI Agent",
        "aliases": ["ai agent", "agent", "agents", "智能体", "ai智能体"],
        "category": "agent_system",
        "query_terms": ['"AI agent"', "agent"],
    },
    {
        "canonical_skill": "Multi-Agent",
        "display_name": "Multi-Agent",
        "aliases": ["multi agent", "multi-agent", "multi agents", "multi-agent system", "多智能体"],
        "category": "agent_system",
        "query_terms": ["multi-agent", '"multi agent"'],
    },
    {
        "canonical_skill": "LangChain",
        "display_name": "LangChain",
        "aliases": ["langchain", "lang chain"],
        "category": "agent_framework",
        "query_terms": ["LangChain"],
    },
    {
        "canonical_skill": "LangGraph",
        "display_name": "LangGraph",
        "aliases": ["langgraph", "lang graph"],
        "category": "agent_framework",
        "query_terms": ["LangGraph"],
    },
    {
        "canonical_skill": "Vector Database",
        "display_name": "Vector Database",
        "aliases": ["vector database", "vector db", "vector store", "vectorstore", "向量数据库", "向量库"],
        "category": "retrieval_infra",
        "query_terms": ['"vector database"', '"vector store"', "FAISS", "Chroma"],
    },
    {
        "canonical_skill": "Embedding",
        "display_name": "Embedding",
        "aliases": ["embedding", "embeddings", "text embedding", "向量化", "嵌入"],
        "category": "retrieval_infra",
        "query_terms": ["embedding", "embeddings"],
    },
    {
        "canonical_skill": "Evaluation",
        "display_name": "Evaluation",
        "aliases": ["evaluation", "eval", "evals", "benchmark", "benchmarks", "评测", "评估"],
        "category": "quality_evaluation",
        "query_terms": ["evaluation", "benchmark", "evals"],
    },
    {
        "canonical_skill": "Prompt Engineering",
        "display_name": "Prompt Engineering",
        "aliases": ["prompt engineering", "prompting", "prompt design", "提示词工程", "提示词"],
        "category": "llm_application",
        "query_terms": ['"prompt engineering"', "prompting"],
    },
    {
        "canonical_skill": "Tool Calling",
        "display_name": "Tool Calling",
        "aliases": ["tool calling", "function calling", "function call", "工具调用", "函数调用"],
        "category": "agent_system",
        "query_terms": ['"tool calling"', '"function calling"'],
    },
    {
        "canonical_skill": "FastAPI",
        "display_name": "FastAPI",
        "aliases": ["fastapi", "fast api"],
        "category": "backend",
        "query_terms": ["FastAPI"],
    },
    {
        "canonical_skill": "Streamlit",
        "display_name": "Streamlit",
        "aliases": ["streamlit"],
        "category": "frontend",
        "query_terms": ["Streamlit"],
    },
    {
        "canonical_skill": "Docker",
        "display_name": "Docker",
        "aliases": ["docker", "container", "containerization", "容器化"],
        "category": "infra",
        "query_terms": ["Docker", "container"],
    },
    {
        "canonical_skill": "MLOps",
        "display_name": "MLOps",
        "aliases": ["mlops", "ml ops", "model deployment", "模型部署"],
        "category": "mlops",
        "query_terms": ["MLOps", '"model deployment"'],
    },
]

_ALIAS_INDEX = {
    normalize_skill_label(alias): entry
    for entry in _CANONICAL_SKILLS
    for alias in entry["aliases"] + [entry["canonical_skill"], entry["display_name"]]
}


def canonicalize_skill(text: Any) -> dict[str, Any]:
    """Map a skill label to a canonical skill record, preserving unknown labels."""
    raw = _raw_skill_text(text)
    normalized = normalize_skill_label(raw)
    entry = _ALIAS_INDEX.get(normalized)
    if entry:
        result = deepcopy(entry)
        result["normalized_key"] = normalize_skill_label(result["canonical_skill"])
        result["aliases_matched"] = [raw] if raw else []
        return result

    display_name = raw.strip() if raw else ""
    normalized_key = normalized or "unknown"
    return {
        "canonical_skill": display_name,
        "display_name": display_name,
        "aliases": [display_name] if display_name else [],
        "aliases_matched": [display_name] if display_name else [],
        "category": "",
        "query_terms": [display_name] if display_name else [],
        "normalized_key": normalized_key,
    }


def canonicalize_skill_list(items: list[Any]) -> list[dict[str, Any]]:
    """Canonicalize a list of skill labels or skill objects and de-duplicate by canonical key."""
    by_key: dict[str, dict[str, Any]] = {}
    for item in items:
        canonical = canonicalize_skill(item)
        key = canonical["normalized_key"]
        if key == "unknown":
            continue
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = canonical
            continue
        _extend_unique(existing["aliases_matched"], canonical.get("aliases_matched", []))
        _extend_unique(existing["query_terms"], canonical.get("query_terms", []))
    return list(by_key.values())


def _raw_skill_text(value: Any) -> str:
    if isinstance(value, dict):
        return str(
            value.get("canonical_skill")
            or value.get("display_name")
            or value.get("name")
            or value.get("skill")
            or ""
        ).strip()
    return str(value or "").strip()


def _extend_unique(target: list, items: list) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)
