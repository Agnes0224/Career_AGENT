"""CareerStrategyAgent: selects a project and produces structured recommendations."""

from __future__ import annotations

import logging
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from core.schema import CareerAgentState, add_message, ensure_state_defaults
from tools.llm_tool import call_qwen_json, qwen_status

logger = logging.getLogger(__name__)

MAX_REFLECTION_ROUNDS = 2
MAX_STRATEGY_CONTEXT_CHARS = 12000
QWEN_STRATEGY_MAX_TOKENS = 4000
QWEN_REVISE_MAX_TOKENS = 2600
REQUIRED_STRATEGY_KEYS = {
    "decision",
    "selected_project",
    "rationale",
    "roadmap_1_2_weeks",
    "resume_bullets",
    "interview_followups",
    "completion_standard",
    "risks",
}


class CareerStrategyOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str
    selected_project: str
    rationale: str
    roadmap_1_2_weeks: list[dict[str, Any]]
    resume_bullets: list[str]
    interview_followups: list[dict[str, Any]]
    completion_standard: list[str]
    risks: list[str]


def _career_strategy_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "career_strategy",
            "strict": True,
            "schema": CareerStrategyOutput.model_json_schema(),
        },
    }


def _truncate_text(value: Any, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def _top_items(value: Any, limit: int) -> list:
    return value[:limit] if isinstance(value, list) else []


def _build_roadmap(project: dict, skill_priorities: list[dict]) -> list[dict]:
    top_skills = [item["skill"] for item in skill_priorities[:4]]
    return [
        {
            "days": "1-2",
            "goal": "Understand baseline repo and define a portfolio-grade fork scope.",
            "tasks": ["Run the project locally", "Map existing architecture", "Select measurable feature upgrades"],
        },
        {
            "days": "3-5",
            "goal": "Add target-role skill coverage.",
            "tasks": [f"Strengthen {skill} with implementation evidence" for skill in top_skills[:3]] or ["Add agent workflow capability"],
        },
        {
            "days": "6-8",
            "goal": "Make the project defensible.",
            "tasks": ["Add evaluation cases", "Write tests for core workflow", "Log failure modes and tradeoffs"],
        },
        {
            "days": "9-12",
            "goal": "Package for resume and interview.",
            "tasks": ["Improve README with architecture diagram", "Record before/after metrics", "Prepare demo script"],
        },
    ]


def _resume_bullets(project: dict, skill_priorities: list[dict]) -> list[str]:
    skills = ", ".join(item["skill"] for item in skill_priorities[:3]) or "AI agent engineering"
    name = project.get("name", "selected GitHub project")
    return [
        f"Forked and extended {name} to build a target-role AI Agent portfolio project covering {skills}.",
        "Added evaluation-driven improvements, documented tradeoffs, and converted an open-source baseline into an interview-ready demo.",
        "Produced a reproducible README, tests, and implementation notes to defend architecture, failure modes, and next-step roadmap.",
    ]


def _interview_questions(project: dict, skill_priorities: list[dict]) -> list[dict]:
    skills = [item["skill"] for item in skill_priorities[:3]] or ["agent architecture"]
    return [
        {
            "question": f"Why did you choose {project.get('name', 'this project')} instead of building from scratch?",
            "expected_answer_points": ["Baseline quality", "Clear modification scope", "Direct role skill coverage"],
        },
        {
            "question": f"How did you validate the {skills[0]} part of the system?",
            "expected_answer_points": ["Evaluation cases", "Metrics or qualitative rubric", "Failure analysis"],
        },
        {
            "question": "What would you improve with another two weeks?",
            "expected_answer_points": ["Better data coverage", "More robust testing", "Deployment or monitoring"],
        },
    ]


def build_deterministic_strategy(state: CareerAgentState) -> dict:
    """Build the reliable fallback strategy without LLM calls."""
    evaluated = state.get("evaluated_projects", [])
    user_projects = state.get("user_profile", {}).get("projects", [])
    skill_priorities = _skill_targets(state)
    instruction = state.get("agent_instructions", {}).get("career_strategy", {})
    best_project = evaluated[0] if evaluated else {}
    comparison = best_project.get("resume_project_comparison", {}) if best_project else {}
    should_upgrade_existing = bool(user_projects) and (
        not best_project or best_project.get("final_score", 0) < 6.0
    )
    if comparison.get("duplicate_risk") == "high" and user_projects:
        should_upgrade_existing = True
    if "high" in str(comparison.get("upgrade_existing_project_fit", "")).lower() and user_projects:
        should_upgrade_existing = True
    decision = "upgrade_existing_project" if should_upgrade_existing else "fork_and_modify_new_github_project"
    preferred_decision = instruction.get("preferred_decision")
    if preferred_decision in {"upgrade_existing_project", "fork_and_modify_new_github_project"}:
        decision = preferred_decision
    selected = best_project
    selected_name = selected.get("full_name") or selected.get("name") or "No selected project"
    if decision == "upgrade_existing_project" and user_projects:
        selected_name = (
            comparison.get("most_similar_resume_project")
            or user_projects[0].get("name")
            or "Existing resume project"
        )
    risks = []
    for risk in _top_items(instruction.get("must_address_risks", []), 5):
        risks.append(f"Supervisor risk to address: {risk}.")
    if selected.get("course_like_risk", {}).get("is_course_like"):
        risks.append("Selected repository has course-like or tutorial signals; validate depth before committing.")
    if selected.get("memory_penalty", {}).get("previously_recommended"):
        risks.append("Selected repository has appeared in recommendation history before.")
    if comparison.get("duplicate_risk") in {"medium", "high"}:
        risks.append(
            f"Resume overlap risk is {comparison.get('duplicate_risk')}; strategy should differentiate or upgrade the existing project."
        )
    if not selected:
        risks.append("No strong GitHub candidate was available, so the strategy is less specific.")
    if not risks:
        risks.append("README- and metadata-based scoring should be manually validated before investing time.")

    completion_standard = [
        "Project runs locally from documented setup steps.",
        "Core workflow has tests or evaluation examples.",
        "README explains architecture, modifications, metrics, and limitations.",
    ]
    for focus in _top_items(instruction.get("completion_standard_focus", []), 5):
        completion_standard.append(f"Completion evidence covers supervisor focus: {focus}.")

    rationale_prefix = ""
    strategy_mode = instruction.get("strategy_mode")
    if strategy_mode:
        rationale_prefix = f"Supervisor strategy mode: {strategy_mode}. "

    return CareerStrategyOutput(
        decision=decision,
        selected_project=selected_name,
        rationale=rationale_prefix + (
            "Best available match to target role gaps; avoids rejected repositories through memory context; "
            "prioritizes changes that can be completed in 1-2 weeks."
            if selected
            else "No strong GitHub candidate was available, so this strategy focuses on improving an existing project."
        ),
        roadmap_1_2_weeks=_build_roadmap(selected, skill_priorities),
        completion_standard=completion_standard,
        resume_bullets=_resume_bullets(selected, skill_priorities),
        interview_followups=_interview_questions(selected, skill_priorities),
        risks=risks,
    ).model_dump()


def _risk_summary(project: dict) -> list[str]:
    risks = []
    course_risk = project.get("course_like_risk", {})
    if course_risk.get("is_course_like"):
        risks.append(
            "Course-like signals: "
            + ", ".join(_top_items(course_risk.get("signals", []), 3))
        )
    if project.get("duplicate_resume_risk"):
        risks.append("Potential overlap with an existing resume project.")
    memory_penalty = project.get("memory_penalty", {})
    if memory_penalty.get("previously_recommended"):
        risks.append("Previously recommended in memory.")
    if memory_penalty.get("rejected"):
        risks.append("Previously rejected by user.")
    if "repository appears stale" in project.get("evaluation_reason", ""):
        risks.append("Repository may be stale.")
    return risks or ["No major deterministic risk flags."]


def _score_reason(project: dict, score_key: str, label: str) -> str:
    score = project.get("subscores", {}).get(score_key)
    if score is None:
        return f"{label} was not separately scored."
    if score >= 7:
        quality = "strong"
    elif score >= 5:
        quality = "moderate"
    else:
        quality = "weak"
    return f"{label} is {quality} based on deterministic subscore {score}."


def _modification_suggestions(project: dict, skill_priorities: list[dict]) -> list[str]:
    suggestions = project.get("modification_suggestions") or project.get("suggested_modifications")
    if isinstance(suggestions, list) and suggestions:
        return [_truncate_text(item, 160) for item in suggestions[:3]]
    covered = set(project.get("covered_skill_gaps", []))
    missing = [item["skill"] for item in skill_priorities if item.get("skill") not in covered][:3]
    if missing:
        return [f"Add or document {skill} capability with tests or evaluation evidence." for skill in missing]
    return ["Add evaluation cases, README architecture notes, and a short demo script."]


def _project_evidence_summary(project: dict, skill_priorities: list[dict], aggressive: bool = False) -> dict:
    covered = project.get("covered_skill_gaps", [])
    missing = [item["skill"] for item in skill_priorities if item.get("skill") not in set(covered)][:5]
    summary = {
        "name": project.get("name"),
        "full_name": project.get("full_name"),
        "html_url": project.get("html_url"),
        "description": _truncate_text(project.get("description", ""), 180 if aggressive else 300),
        "final_score": project.get("final_score"),
        "score_breakdown": project.get("subscores", {}),
        "covered_gaps": covered,
        "missing_gaps": missing,
        "why_relevant": _truncate_text(project.get("evaluation_reason", ""), 180 if aggressive else 320),
        "main_risks": _risk_summary(project)[:3],
        "feasibility_reason": _score_reason(project, "feasibility", "1-2 week feasibility"),
        "interview_defensibility_reason": _score_reason(project, "interview_defensibility", "Interview defensibility"),
        "course_like_risk": {
            "is_course_like": project.get("course_like_risk", {}).get("is_course_like", False),
            "risk_level": project.get("course_like_risk", {}).get("risk_level", "unknown"),
        },
        "resume_project_comparison": {
            "status": project.get("resume_project_comparison", {}).get("status"),
            "most_similar_resume_project": project.get("resume_project_comparison", {}).get("most_similar_resume_project"),
            "duplicate_risk": project.get("resume_project_comparison", {}).get("duplicate_risk"),
            "new_skill_value": _top_items(project.get("resume_project_comparison", {}).get("new_skill_value", []), 5),
            "differentiation_opportunities": _top_items(
                project.get("resume_project_comparison", {}).get("differentiation_opportunities", []),
                5,
            ),
            "upgrade_existing_project_fit": _truncate_text(
                project.get("resume_project_comparison", {}).get("upgrade_existing_project_fit", ""),
                160,
            ),
            "fork_new_project_fit": _truncate_text(
                project.get("resume_project_comparison", {}).get("fork_new_project_fit", ""),
                160,
            ),
        },
        "top_course_like_signals": _top_items(project.get("course_like_risk", {}).get("signals", []), 3),
        "top_modification_suggestions": _modification_suggestions(project, skill_priorities),
        "resume_value": (
            f"Score {project.get('final_score', 'N/A')} with coverage of "
            f"{', '.join(covered[:4]) if covered else 'few explicit gaps'}."
        ),
    }
    if aggressive:
        summary.pop("missing_gaps", None)
        summary.pop("top_modification_suggestions", None)
    return summary


def _skill_priority_summary(priorities: list[dict], aggressive: bool = False) -> list[dict]:
    return [
        {
            "skill": item.get("skill"),
            "canonical_skill": item.get("canonical_skill", item.get("skill")),
            "display_name": item.get("display_name", item.get("skill")),
            "category": item.get("category"),
            "jd_frequency": item.get("jd_frequency", item.get("frequency")),
            "jd_importance": item.get("jd_importance", item.get("importance")),
            "resume_status": item.get("resume_status"),
            "priority_type": item.get("priority_type"),
            "priority_score": item.get("priority_score", item.get("priority")),
            "query_terms": _top_items(item.get("query_terms", []), 4),
            "recommended_project_focus": _top_items(item.get("recommended_project_focus", []), 4),
            "reason": _truncate_text(item.get("reason", ""), 100 if aggressive else 180),
        }
        for item in priorities
    ]


def build_compact_strategy_context(state: CareerAgentState, project_limit: int = 5, aggressive: bool = False) -> dict:
    """Build a compact Qwen context from deterministic ProjectAgent evidence."""
    raw_skill_priorities = _skill_targets(state)[:10 if not aggressive else 8]
    skill_priorities = _skill_priority_summary(raw_skill_priorities, aggressive=aggressive)
    user_profile = state.get("user_profile", {})
    user_projects = _top_items(user_profile.get("projects", []), 5 if not aggressive else 3)
    memory = state.get("memory_context", {})
    search_reflection = state.get("quality_flags", {}).get("project_search", {})
    strategy_instruction = state.get("agent_instructions", {}).get("career_strategy", {})

    return {
        "target_role": state.get("target_role", ""),
        "user_profile_summary": {
            "skills": _top_items(user_profile.get("skills", []), 20),
            "experience_signals": user_profile.get("experience_signals", {}),
            "raw_length": user_profile.get("raw_length"),
        },
        "skill_priorities": skill_priorities,
        "skill_gaps": _skill_priority_summary(state.get("skill_gaps", [])[:8], aggressive=aggressive),
        "existing_resume_projects": [
            {
                "name": _truncate_text(project.get("name", ""), 120),
                "summary": _truncate_text(project.get("summary", ""), 220 if not aggressive else 140),
                "skills": _top_items(project.get("skills", []), 8),
            }
            for project in user_projects
        ],
        "project_evidence_summary": [
            _project_evidence_summary(project, skill_priorities, aggressive=aggressive)
            for project in state.get("evaluated_projects", [])[:project_limit]
        ],
        "search_reflection": {
            "is_low_quality": search_reflection.get("is_low_quality"),
            "quality_score": search_reflection.get("quality_score"),
            "flags": _top_items(search_reflection.get("flags", []), 8),
            "summary": _truncate_text(search_reflection.get("summary", ""), 260 if not aggressive else 160),
        },
        "supervisor_strategy_instruction": {
            "strategy_mode": strategy_instruction.get("strategy_mode"),
            "must_address_risks": _top_items(strategy_instruction.get("must_address_risks", []), 8),
            "preferred_decision": strategy_instruction.get("preferred_decision"),
            "completion_standard_focus": _top_items(strategy_instruction.get("completion_standard_focus", []), 8),
        },
        "memory_preference_summary": {
            "recommended_repo_count": len(memory.get("recommended_repo_urls", [])),
            "rejected_repo_count": len(memory.get("rejected_repo_urls", [])),
            "preference_rules": [
                _truncate_text(rule, 160) for rule in _top_items(memory.get("preference_rules", []), 5)
            ],
            "filtering_rules": [
                _truncate_text(rule, 160) for rule in _top_items(memory.get("filtering_rules", []), 5)
            ],
        },
        "required_decisions": ["upgrade_existing_project", "fork_and_modify_new_github_project"],
        "required_sections": sorted(REQUIRED_STRATEGY_KEYS),
    }


def _context_size(context: dict) -> int:
    return len(json.dumps(context, ensure_ascii=True, sort_keys=True))


def _prepare_strategy_context(state: CareerAgentState) -> dict:
    context = build_compact_strategy_context(state, project_limit=5)
    truncated = False
    if _context_size(context) > MAX_STRATEGY_CONTEXT_CHARS:
        truncated = True
        context = build_compact_strategy_context(state, project_limit=3, aggressive=True)

    state["quality_flags"]["strategy_context_truncated"] = truncated
    state["quality_flags"]["strategy_context_size"] = _context_size(context)
    state["quality_flags"]["strategy_projects_passed_to_llm"] = len(context.get("project_evidence_summary", []))
    return context


def _valid_strategy(strategy: Any) -> bool:
    return _validate_strategy_output(strategy)[0] is not None


def _minimal_strategy_normalization(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    normalized = dict(value)
    for key in ("roadmap_1_2_weeks", "resume_bullets", "interview_followups", "completion_standard", "risks"):
        if normalized.get(key) is None:
            normalized[key] = []
    return normalized


def _validate_strategy_output(value: Any) -> tuple[dict | None, str | None]:
    try:
        strategy = CareerStrategyOutput.model_validate(_minimal_strategy_normalization(value))
    except ValidationError as exc:
        return None, str(exc)
    return strategy.model_dump(), None


def _fallback_quality(reason: str) -> dict:
    return {
        "score": 0,
        "summary": reason,
        "fallback_reason": reason,
        "revision_performed": False,
        "fallback_used": True,
    }


def _partial_qwen_quality(reason: str, score: Any = 0, summary: str | None = None) -> dict:
    return {
        "score": score or 0,
        "summary": summary or reason,
        "fallback_reason": None,
        "degraded_reason": reason,
        "revision_performed": False,
        "fallback_used": False,
        "partial_qwen_used": True,
    }


def _build_revision_payload(context: dict, strategy: dict, critique: dict) -> dict:
    return {
        "target_role": context.get("target_role", ""),
        "selected_project_evidence": _top_items(context.get("project_evidence_summary", []), 1),
        "skill_priorities": _top_items(context.get("skill_priorities", context.get("skill_gaps", [])), 6),
        "current_strategy": strategy,
        "revision_instructions": critique.get("revision_instructions", critique.get("summary", "")),
        "required_sections": sorted(REQUIRED_STRATEGY_KEYS),
    }


def _qwen_strategy(state: CareerAgentState, fallback: dict) -> tuple[dict, list[dict], dict]:
    trace: list[dict] = []
    context = _prepare_strategy_context(state)
    draft = call_qwen_json(
        "career_strategy_draft",
        (
            "You are CareerStrategyAgent. Draft JSON for a 1-2 week AI Agent "
            "internship portfolio strategy from compact evidence."
        ),
        context,
        max_tokens=QWEN_STRATEGY_MAX_TOKENS,
        response_format=_career_strategy_response_format(),
    )
    trace.append(
        {
            "phase": "draft",
            "round": "",
            "qwen_ok": draft.ok,
            "error": draft.error,
            "raw_preview": _truncate_text(draft.raw, 240) if draft.raw else "",
        }
    )
    if not draft.ok:
        return fallback, trace, _fallback_quality(draft.error or "Qwen draft was invalid.")

    strategy, draft_validation_error = _validate_strategy_output(draft.data)
    if strategy is None:
        return fallback, trace, _fallback_quality(f"Qwen draft schema validation failed: {draft_validation_error}")
    revision_performed = False
    quality_score = 0
    critique_summary = "No critique completed."

    for round_index in range(MAX_REFLECTION_ROUNDS):
        critique = call_qwen_json(
            "career_strategy_critique",
            (
                "Critique the strategy as JSON. Check decision clarity, selected "
                "project rationale, skill gap coverage, resume differentiation, "
                "1-2 week feasibility, completion standard, resume bullets, "
                "interview answer points, and risks. Return needs_revision, "
                "quality_score, summary, and revision_instructions."
            ),
            {"compact_context": context, "strategy": strategy, "criteria": list(REQUIRED_STRATEGY_KEYS)},
            max_tokens=1200,
        )
        trace.append(
            {
                "phase": "critique",
                "round": round_index + 1,
                "qwen_ok": critique.ok,
                "error": critique.error,
                "result": critique.data,
            }
        )
        if not critique.ok or not isinstance(critique.data, dict):
            reason = critique.error or "Qwen critique was invalid."
            return strategy, trace, _partial_qwen_quality(reason, quality_score, critique_summary)

        quality_score = critique.data.get("quality_score", quality_score)
        critique_summary = critique.data.get("summary", critique_summary)
        needs_revision = bool(critique.data.get("needs_revision"))
        if not needs_revision:
            break

        revise = call_qwen_json(
            "career_strategy_revise",
            (
                "Revise the strategy JSON using only the selected project evidence "
                "and critique instructions."
            ),
            _build_revision_payload(context, strategy, critique.data),
            max_tokens=QWEN_REVISE_MAX_TOKENS,
            response_format=_career_strategy_response_format(),
        )
        trace.append(
            {
                "phase": "revise",
                "round": round_index + 1,
                "qwen_ok": revise.ok,
                "error": revise.error,
            }
        )
        if not revise.ok:
            reason = revise.error or "Qwen revision was invalid."
            return strategy, trace, _partial_qwen_quality(reason, quality_score, critique_summary)
        revised_strategy, revise_validation_error = _validate_strategy_output(revise.data)
        if revised_strategy is None:
            reason = f"Qwen revision schema validation failed: {revise_validation_error}"
            return strategy, trace, _partial_qwen_quality(reason, quality_score, critique_summary)
        strategy = revised_strategy
        revision_performed = True

    return (
        strategy,
        trace,
        {
            "score": quality_score,
            "summary": critique_summary,
            "fallback_reason": None,
            "revision_performed": revision_performed,
            "fallback_used": False,
        },
    )


def career_strategy_agent(state: CareerAgentState) -> CareerAgentState:
    """Generate structured JSON strategy from evaluated projects and skill gaps."""
    logger.debug("=" * 60)
    logger.debug("ENTERING career_strategy_agent")
    ensure_state_defaults(state)
    
    evaluated = state.get("evaluated_projects", [])
    best_project = evaluated[0] if evaluated else {}
    
    logger.debug("  Evaluated projects: %d", len(evaluated))
    fallback = build_deterministic_strategy(state)
    state["quality_flags"]["qwen"] = qwen_status()
    strategy, reflection_trace, strategy_quality = _qwen_strategy(state, fallback)
    decision = strategy.get("decision", fallback.get("decision"))

    state["career_strategy"] = strategy
    state["quality_flags"]["strategy_generated"] = True
    state["quality_flags"]["strategy_reflection_trace"] = reflection_trace
    state["quality_flags"]["strategy_quality"] = strategy_quality
    
    logger.info(
        "CAREER_STRATEGY completed: decision=%s, top_project=%s, score=%.2f, fallback=%s",
        decision,
        best_project.get("name", "N/A"),
        best_project.get("final_score", 0),
        strategy_quality.get("fallback_used"),
    )
    logger.debug("  Generated strategy with %d resume bullets", len(strategy["resume_bullets"]))
    logger.debug("COMPLETED career_strategy_agent")
    logger.debug("=" * 60)
    return add_message(state, "career_strategy", f"Generated strategy: {decision}.")


def _skill_targets(state: CareerAgentState) -> list[dict]:
    return state.get("skill_priorities") or state.get("skill_gaps", [])
