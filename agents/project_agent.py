"""ProjectAgent: searches GitHub and evaluates candidate projects."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from core.config import DEFAULT_SEARCH_LIMIT
from core.schema import CareerAgentState, add_message, ensure_state_defaults
from tools.github_tool import GitHubAPIError, sanitize_github_query, search_projects
from tools.llm_tool import call_qwen_json, qwen_status
from tools.scoring_tool import (
    apply_resume_project_comparison,
    build_project_search_supervisor_signal,
    evaluate_project,
    reflect_search_quality,
)
from tools.skill_normalizer import canonicalize_skill

logger = logging.getLogger(__name__)

MAX_SEARCH_ROUNDS = 3
MAX_COMPARISON_PROJECTS = 12
ALLOWED_REACT_ACTIONS = {
    "generate_queries",
    "search_github",
    "fetch_readmes",
    "score_projects",
    "reflect_search_quality",
    "refine_queries",
    "stop",
}


class ResumeProjectComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    most_similar_resume_project: str = ""
    overlap_skills: list[str] = []
    new_skill_value: list[str] = []
    duplicate_risk: str = "low"
    differentiation_opportunities: list[str] = []
    upgrade_existing_project_fit: str = ""
    fork_new_project_fit: str = ""
    comparison_reason: str = ""


def _comparison_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "resume_project_comparison",
            "strict": True,
            "schema": ResumeProjectComparison.model_json_schema(),
        },
    }


def generate_github_queries(
    skill_gaps: list[dict],
    target_role: str,
    retry_index: int = 0,
    instruction: dict | None = None,
) -> list[str]:
    """Generate GitHub search queries from priority-ranked, canonicalized skills."""
    instruction = instruction or {}
    focus_skills = [_canonical_query_term(skill) for skill in instruction.get("focus_skills", [])]
    focus_skills = [skill for skill in focus_skills if skill]
    ranked_skills = _ranked_query_terms(skill_gaps)
    skills = focus_skills[:5] or ranked_skills or ["LangGraph", "RAG", "agent"]
    weak_skills = _ranked_query_terms(
        [gap for gap in skill_gaps if gap.get("resume_status") in {"missing", "present_weak"}]
    ) or skills
    agent_context = _agent_context_terms(skill_gaps)
    role_terms = sanitize_github_query(target_role or "ai agent internship")
    strategy = sanitize_github_query(str(instruction.get("search_strategy", "") or ""))
    avoid_terms = [sanitize_github_query(str(term)) for term in instruction.get("avoid_patterns", [])]
    avoid_terms = [term for term in avoid_terms if term]
    avoid_suffix = " ".join(f"-{term}" for term in avoid_terms[:4])
    if retry_index == 0:
        queries = [
            f'{" ".join(skills[:3])} portfolio {role_terms} in:readme language:Python pushed:>2024-01-01',
            f'{" ".join(weak_skills[:2])} implementation agent in:readme stars:10..5000 language:Python',
            f'{" ".join(agent_context[:3])} in:readme language:Python',
        ]
    else:
        queries = [
            f'{" ".join(weak_skills[:4])} project in:readme language:Python pushed:>2024-01-01',
            f'agent evaluation {" ".join(skills[:3])} in:readme stars:5..2000',
            f'RAG multi-agent {" ".join(agent_context[:2])} portfolio in:readme language:Python',
        ]
    if strategy:
        queries[0] = f"{queries[0]} {strategy}"
    if avoid_suffix:
        queries = [f"{query} {avoid_suffix}" for query in queries]
    sanitized = [sanitize_github_query(query) for query in queries]
    return [query for query in sanitized if query]


def _ranked_query_terms(skill_priorities: list[dict]) -> list[str]:
    terms: list[str] = []
    for item in sorted(skill_priorities, key=lambda skill: skill.get("priority_score", skill.get("priority", 0)), reverse=True):
        for term in _query_terms_for_priority(item):
            if term not in terms:
                terms.append(term)
            if len(terms) >= 6:
                return terms
    return terms


def _query_terms_for_priority(item: dict) -> list[str]:
    candidates = item.get("query_terms") or []
    if not candidates:
        candidates = canonicalize_skill(item).get("query_terms", [])
    cleaned = [_clean_query_term(term) for term in candidates]
    cleaned = [term for term in cleaned if term]
    if cleaned:
        return cleaned[:2]
    fallback = _clean_query_term(item.get("canonical_skill") or item.get("skill") or "")
    return [fallback] if fallback else []


def _canonical_query_term(skill: str) -> str:
    terms = canonicalize_skill(skill).get("query_terms", [])
    for term in terms:
        cleaned = _clean_query_term(term)
        if cleaned:
            return cleaned
    return _clean_query_term(skill)


def _clean_query_term(term: str) -> str:
    text = sanitize_github_query(str(term or "").strip())
    if not text or not text.isascii():
        return ""
    return text


def _agent_context_terms(skill_priorities: list[dict]) -> list[str]:
    terms = _ranked_query_terms(skill_priorities)
    defaults = ["agent", "RAG", "LangGraph", "evaluation", "tool calling", "FastAPI"]
    for term in defaults:
        if term not in terms:
            terms.append(term)
    return terms[:6]


def _trace(trace: list[dict], round_number: int, action: str, observation: dict[str, Any]) -> None:
    trace.append({"round": round_number, "action": action, "observation": observation})


def _filter_rejected(candidates: list[dict], memory: dict) -> list[dict]:
    rejected = set(memory.get("rejected_repo_urls", []))
    return [project for project in candidates if project.get("html_url") not in rejected]


def _score_candidates(candidates: list[dict], state: CareerAgentState, memory: dict) -> list[dict]:
    skill_targets = _skill_targets(state)
    evaluated = [
        evaluate_project(project, skill_targets, state.get("user_profile", {}), memory)
        for project in candidates
    ]
    evaluated = _compare_against_resume_projects(evaluated, state)
    evaluated.sort(key=lambda project: project.get("final_score", 0), reverse=True)
    return evaluated


def _compare_against_resume_projects(evaluated: list[dict], state: CareerAgentState) -> list[dict]:
    resume_projects = state.get("user_profile", {}).get("projects", [])
    if not resume_projects:
        return [
            {**project, "resume_project_comparison": {"status": "skipped", "duplicate_risk": "low"}}
            for project in evaluated
        ]

    compared = []
    for index, project in enumerate(evaluated):
        if index >= MAX_COMPARISON_PROJECTS:
            compared.append(
                {**project, "resume_project_comparison": {"status": "skipped", "duplicate_risk": "low"}}
            )
            continue
        comparison = _llm_compare_resume_project(project, resume_projects, state)
        compared.append(apply_resume_project_comparison(project, comparison))
    return compared


def _llm_compare_resume_project(project: dict, resume_projects: list[dict], state: CareerAgentState) -> dict:
    payload = {
        "target_role": state.get("target_role", ""),
        "skill_priorities": _skill_targets(state)[:8],
        "resume_projects": [_compact_resume_project(project) for project in resume_projects[:8]],
        "github_project": _compact_github_project(project),
        "decision_goal": (
            "Judge whether this GitHub project duplicates existing resume projects, "
            "adds new portfolio value, or suggests upgrading an existing project."
        ),
    }
    result = call_qwen_json(
        "resume_project_comparison",
        (
            "Compare structured resume projects against one GitHub project. Return JSON only. "
            "Use duplicate_risk low, medium, or high. Do not invent metrics."
        ),
        payload,
        max_tokens=1200,
        response_format=_comparison_response_format(),
    )
    if not result.ok or not result.data:
        return {
            "status": "failed",
            "duplicate_risk": "low",
            "comparison_reason": result.error or "Qwen comparison returned no data.",
        }
    try:
        comparison = ResumeProjectComparison.model_validate(result.data).model_dump()
    except ValidationError as exc:
        return {
            "status": "failed",
            "duplicate_risk": "low",
            "comparison_reason": f"Comparison schema validation failed: {exc}",
        }
    if comparison.get("duplicate_risk") not in {"low", "medium", "high"}:
        comparison["duplicate_risk"] = "low"
    comparison["status"] = "completed"
    return comparison


def _compact_resume_project(project: dict) -> dict:
    return {
        "name": project.get("name", ""),
        "description": project.get("description") or project.get("summary", ""),
        "role": project.get("role", ""),
        "problem": project.get("problem", ""),
        "technical_stack": project.get("technical_stack", project.get("skills", []))[:12],
        "agent_patterns": project.get("agent_patterns", [])[:8],
        "responsibilities": project.get("responsibilities", [])[:8],
        "achievements": project.get("achievements", [])[:8],
        "difficulty": project.get("difficulty", [])[:6],
        "skills_demonstrated": project.get("skills_demonstrated", project.get("skills", []))[:12],
        "maturity": project.get("maturity", ""),
        "resume_value": project.get("resume_value", ""),
    }


def _compact_github_project(project: dict) -> dict:
    return {
        "name": project.get("full_name") or project.get("name", ""),
        "description": project.get("description", ""),
        "topics": project.get("topics", [])[:12],
        "covered_skill_gaps": project.get("covered_skill_gaps", []),
        "evaluation_reason": project.get("evaluation_reason", ""),
        "subscores": project.get("subscores", {}),
        "readme_excerpt": str(project.get("readme", ""))[:1200],
        "stars": project.get("stargazers_count", 0),
        "updated_at": project.get("updated_at"),
    }


def _quality_value(reflection: dict) -> float:
    return float(reflection.get("quality_score") or 0)


def _qwen_refine_queries(
    current_queries: list[str],
    reflection: dict,
    state: CareerAgentState,
    round_index: int,
) -> tuple[list[str] | None, dict]:
    payload = {
        "allowed_actions": sorted(ALLOWED_REACT_ACTIONS),
        "required_action": "refine_queries",
        "current_queries": current_queries,
        "search_reflection": reflection,
        "skill_priorities": _skill_targets(state)[:8],
        "target_role": state.get("target_role", ""),
        "round": round_index + 1,
    }
    result = call_qwen_json(
        "project_agent_refine_queries",
        (
            "You are the ProjectAgent query-refinement judge. Choose only the "
            "refine_queries action and suggest 1-3 GitHub search queries. Do not "
            "score repositories or request tools."
        ),
        payload,
    )
    meta = {"qwen_ok": result.ok, "error": result.error, "model": result.model}
    if not result.ok or not result.data:
        return None, meta

    action = result.data.get("action")
    if action not in ALLOWED_REACT_ACTIONS:
        meta["invalid_action"] = action
        return None, meta
    if action != "refine_queries":
        meta["invalid_action"] = action
        return None, meta

    queries = result.data.get("queries")
    if not isinstance(queries, list):
        meta["invalid_queries"] = True
        return None, meta
    sanitized = [sanitize_github_query(str(query)) for query in queries]
    cleaned = [query for query in sanitized if query][:3]
    if not cleaned:
        meta["invalid_queries"] = True
        return None, meta
    meta["rationale"] = result.data.get("rationale", "")
    return cleaned, meta


def project_agent(state: CareerAgentState) -> CareerAgentState:
    """Search and score GitHub projects with a bounded internal ReAct loop."""
    logger.debug("=" * 60)
    logger.debug("ENTERING project_agent")
    ensure_state_defaults(state)
    memory = state.get("memory_context", {})
    trace: list[dict] = []
    best_candidates: list[dict] = []
    best_evaluated: list[dict] = []
    best_reflection: dict | None = None
    best_queries: list[str] = []
    next_queries: list[str] | None = None
    qwen = qwen_status()
    state["quality_flags"]["qwen"] = qwen
    project_instruction = state.get("agent_instructions", {}).get("project_agent", {})

    try:
        for round_index in range(MAX_SEARCH_ROUNDS):
            round_number = round_index + 1
            queries = next_queries or generate_github_queries(
                _skill_targets(state),
                state.get("target_role", ""),
                round_index,
                project_instruction,
            )
            _trace(trace, round_number, "generate_queries", {"queries": queries})
            best_queries = queries

            candidates = search_projects(queries, per_query=DEFAULT_SEARCH_LIMIT, include_readme=True)
            _trace(trace, round_number, "search_github", {"candidate_count": len(candidates)})
            _trace(trace, round_number, "fetch_readmes", {"handled_by": "github_tool.search_projects"})

            candidates = _filter_rejected(candidates, memory)
            evaluated = _score_candidates(candidates, state, memory)
            _trace(
                trace,
                round_number,
                "score_projects",
                {
                    "evaluated_count": len(evaluated),
                    "top_score": evaluated[0].get("final_score") if evaluated else 0,
                },
            )

            reflection = reflect_search_quality(evaluated, memory)
            _trace(
                trace,
                round_number,
                "reflect_search_quality",
                {
                    "is_low_quality": reflection.get("is_low_quality"),
                    "quality_score": reflection.get("quality_score"),
                    "flags": reflection.get("flags", []),
                },
            )

            if best_reflection is None or _quality_value(reflection) >= _quality_value(best_reflection):
                best_candidates = candidates
                best_evaluated = evaluated
                best_reflection = reflection
                best_queries = queries

            if not reflection.get("is_low_quality"):
                _trace(trace, round_number, "stop", {"reason": "search_quality_acceptable"})
                break

            if round_index == MAX_SEARCH_ROUNDS - 1:
                _trace(trace, round_number, "stop", {"reason": "max_search_rounds_reached"})
                break

            refined, refine_meta = _qwen_refine_queries(queries, reflection, state, round_index)
            if refined is None:
                refined = generate_github_queries(
                    _skill_targets(state),
                    state.get("target_role", ""),
                    round_index + 1,
                    project_instruction,
                )
                refine_meta["fallback"] = "deterministic_queries"
            _trace(trace, round_number, "refine_queries", {**refine_meta, "queries": refined})
            next_queries = refined

        final_reflection = best_reflection or reflect_search_quality([], memory)
        state["github_queries"] = best_queries
        state["candidate_projects"] = best_candidates
        state["evaluated_projects"] = best_evaluated
        state["quality_flags"]["project_search"] = final_reflection
        state["quality_flags"]["project_search_supervisor_signal"] = build_project_search_supervisor_signal(
            best_evaluated,
            final_reflection,
            len(best_candidates),
        )
        state["quality_flags"]["github_error"] = None
        state["quality_flags"]["project_react_trace"] = trace
        state["quality_flags"]["project_agent_exhausted"] = True

        search_quality = "low" if final_reflection.get("is_low_quality") else "acceptable"
        logger.info(
            "PROJECT_AGENT completed: rounds=%d, candidates=%d, evaluated=%d, search_quality=%s",
            len({step["round"] for step in trace}),
            len(best_candidates),
            len(best_evaluated),
            search_quality,
        )
        logger.debug("COMPLETED project_agent - Evaluated %d repositories", len(best_evaluated))
        logger.debug("=" * 60)
        return add_message(
            state,
            "project_agent",
            f"Evaluated {len(best_evaluated)} repositories. {final_reflection['summary']}",
        )
    except GitHubAPIError as exc:
        logger.error("GitHub API error: %s", exc)
        state["quality_flags"]["github_error"] = str(exc)
        state["quality_flags"]["project_search"] = {
            "is_low_quality": True,
            "flags": ["github_api_error"],
            "summary": str(exc),
        }
        state["quality_flags"]["project_search_supervisor_signal"] = build_project_search_supervisor_signal(
            [],
            state["quality_flags"]["project_search"],
            0,
            status="failed",
        )
        state["quality_flags"]["project_react_trace"] = trace
        state["quality_flags"]["project_agent_exhausted"] = True
        logger.debug("COMPLETED project_agent - Error occurred")
        logger.debug("=" * 60)
        return add_message(state, "project_agent", f"GitHub API error: {exc}")


def _skill_targets(state: CareerAgentState) -> list[dict]:
    return state.get("skill_priorities") or state.get("skill_gaps", [])
