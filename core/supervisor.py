"""LLM-powered supervisor for selecting the next graph action."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.schema import CareerAgentState, SUPERVISOR_ACTIONS, add_message, ensure_state_defaults
from tools.llm_tool import call_qwen_json, qwen_status

logger = logging.getLogger(__name__)

MIN_SUPERVISOR_CONFIDENCE = 0.6
MAX_SUPERVISOR_STEPS = 12
SUPERVISOR_MODE = "llm_direct_no_rule_fallback"


class SupervisorDecision(BaseModel):
    """Strict shape for LLM supervisor routing decisions."""

    model_config = ConfigDict(extra="forbid")

    next_action: str
    reason: str
    confidence: float = Field(ge=0, le=1)
    risk_flags: list[str] = []
    agent_instructions: dict[str, Any] = {}
    expected_state_change: str | None = None


def _supervisor_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "supervisor_decision",
            "strict": True,
            "schema": SupervisorDecision.model_json_schema(),
        },
    }


def supervisor_node(state: CareerAgentState) -> CareerAgentState:
    """Choose the next action with LLM strategy and deterministic guardrails."""
    logger.debug("SUPERVISOR_NODE: Evaluating current state")
    ensure_state_defaults(state)
    retries = state["retry_count"]
    retries["supervisor"] = retries.get("supervisor", 0) + 1

    if retries["supervisor"] > MAX_SUPERVISOR_STEPS:
        trace_entry = _trace_entry(
            final_action="FINAL_REPORT",
            source="forced_final_report",
            decision_failure_reason="max_supervisor_steps_exceeded",
        )
        state["agent_instructions"] = {}
        _append_supervisor_trace(state, trace_entry)
        state["quality_flags"]["supervisor_decision_failed"] = True
        state["quality_flags"]["supervisor_mode"] = SUPERVISOR_MODE
        state["next_action"] = "FINAL_REPORT"
        logger.warning("SUPERVISOR forced FINAL_REPORT after exceeding max steps")
        return add_message(state, "supervisor", "Next action: FINAL_REPORT. Reason: max supervisor steps exceeded.")

    action, trace_entry = decide_next_action_with_llm(state)
    instructions = trace_entry.get("agent_instructions") or {}
    state["agent_instructions"] = instructions if isinstance(instructions, dict) else {}
    state["quality_flags"]["agent_instructions"] = state["agent_instructions"]
    _append_supervisor_trace(state, trace_entry)
    state["quality_flags"]["supervisor_mode"] = SUPERVISOR_MODE
    state["quality_flags"]["supervisor_decision_failed"] = bool(trace_entry.get("decision_failure_reason"))
    state["next_action"] = action
    logger.info("SUPERVISOR -> %s", action)
    logger.debug("SUPERVISOR_NODE: Decided action = %s", action)
    logger.debug("-" * 60)
    reason = trace_entry.get("reason") or trace_entry.get("decision_failure_reason") or "No reason provided."
    return add_message(state, "supervisor", f"Next action: {action}. Reason: {reason}")


def decide_next_action_with_llm(state: CareerAgentState) -> tuple[str, dict]:
    """Use Qwen for routing; fail closed to FINAL_REPORT if no valid LLM decision exists."""
    ensure_state_defaults(state)
    context = build_supervisor_context(state)
    result = call_qwen_json(
        "supervisor_decision",
        (
            "You are the Career Agent supervisor. Choose the next action from the allowed "
            "actions only. Use downstream quality signals to make cross-stage tradeoffs, "
            "and issue compact instructions to ProjectAgent or CareerStrategyAgent when useful. "
            "Do not invent tools or modify project scores."
        ),
        context,
        max_tokens=1200,
        response_format=_supervisor_response_format(),
    )

    if not result.ok or not result.data:
        return "FINAL_REPORT", _trace_entry(
            final_action="FINAL_REPORT",
            source="llm_decision_failed",
            decision_failure_reason=result.error or "LLM supervisor returned no data.",
            qwen_ok=result.ok,
            context=context,
        )

    decision, validation_error = _validate_decision(result.data)
    if decision is None:
        return "FINAL_REPORT", _trace_entry(
            llm_action=result.data.get("next_action") if isinstance(result.data, dict) else None,
            final_action="FINAL_REPORT",
            source="llm_decision_failed",
            decision_failure_reason=f"Supervisor decision schema validation failed: {validation_error}",
            qwen_ok=result.ok,
            raw_decision=result.data,
            context=context,
        )

    guardrail_error = _guardrail_error(decision, state)
    if guardrail_error:
        return "FINAL_REPORT", _trace_entry(
            llm_action=decision.next_action,
            final_action="FINAL_REPORT",
            source="llm_guardrail_blocked",
            decision_failure_reason=guardrail_error,
            qwen_ok=result.ok,
            decision=decision,
            context=context,
        )

    instructions = _normalized_instructions(decision, state)
    return decision.next_action, _trace_entry(
        llm_action=decision.next_action,
        final_action=decision.next_action,
        source="llm",
        qwen_ok=result.ok,
        decision=decision,
        agent_instructions=instructions,
        context=context,
    )


def build_supervisor_context(state: CareerAgentState) -> dict:
    """Build compact state evidence for the LLM supervisor."""
    ensure_state_defaults(state)
    quality = state.get("quality_flags", {})
    memory = state.get("memory_context", {})
    projects = state.get("evaluated_projects", [])
    strategy_quality = quality.get("strategy_quality", {})
    signal = quality.get("project_search_supervisor_signal") or _fallback_project_signal(state)
    return {
        "supervisor_mode": SUPERVISOR_MODE,
        "qwen_status": qwen_status(),
        "target_role": state.get("target_role", ""),
        "state_completeness": {
            "has_user_profile": bool(state.get("user_profile")),
            "has_jd_requirements": bool(state.get("jd_requirements")),
            "skill_priority_count": len(state.get("skill_priorities", [])),
            "skill_gap_count": len(state.get("skill_gaps", [])),
            "evaluated_project_count": len(projects),
            "has_career_strategy": bool(state.get("career_strategy")),
            "memory_updated": bool(quality.get("memory_updated")),
        },
        "project_search_summary": signal,
        "strategy_summary": {
            "has_strategy": bool(state.get("career_strategy")),
            "quality_score": strategy_quality.get("score"),
            "fallback_used": strategy_quality.get("fallback_used"),
            "partial_qwen_used": strategy_quality.get("partial_qwen_used"),
            "summary": strategy_quality.get("summary"),
        },
        "memory_summary": {
            "recommended_repo_count": len(memory.get("recommended_repo_urls", [])),
            "rejected_repo_count": len(memory.get("rejected_repo_urls", [])),
            "preference_rule_count": len(memory.get("preference_rules", {})),
            "filtering_rule_count": len(memory.get("filtering_rules", {})),
        },
        "retry_summary": state.get("retry_count", {}),
        "allowed_actions": SUPERVISOR_ACTIONS,
        "hard_constraints": [
            "If user_profile or jd_requirements is missing, choose PARSE_INFO or FINAL_REPORT only.",
            "Do not choose UPDATE_MEMORY before career_strategy exists.",
            "Do not choose an action outside allowed_actions.",
            "If no evaluated projects exist, GENERATE_CAREER_STRATEGY is allowed only for an existing-project strategy instruction.",
            "FINAL_REPORT is always allowed when you can explain why continuing is not useful.",
        ],
    }


def _fallback_project_signal(state: CareerAgentState) -> dict:
    projects = state.get("evaluated_projects", [])
    quality = state.get("quality_flags", {})
    if quality.get("github_error"):
        return {
            "status": "failed",
            "quality_level": "failed",
            "candidate_count": len(state.get("candidate_projects", [])),
            "evaluated_count": len(projects),
            "top_score": 0,
            "average_score": 0,
            "minimum_viable_project_found": False,
            "blocking_issues": ["github_api_error"],
            "recoverable_issues": [],
            "recommended_route": "final_report_with_error",
            "top_projects_snapshot": [],
        }
    return {
        "status": "completed" if projects else "not_started",
        "quality_level": "acceptable" if projects else "failed",
        "candidate_count": len(state.get("candidate_projects", [])),
        "evaluated_count": len(projects),
        "top_score": projects[0].get("final_score", 0) if projects else 0,
        "average_score": round(sum(p.get("final_score", 0) for p in projects) / len(projects), 2) if projects else 0,
        "minimum_viable_project_found": bool(projects and projects[0].get("final_score", 0) >= 6.0),
        "blocking_issues": [] if projects else ["project_search_not_run"],
        "recoverable_issues": [],
        "recommended_route": "proceed_with_risk_disclosure" if projects else "retry_search",
        "top_projects_snapshot": [_project_snapshot(project) for project in projects[:3]],
    }


def _project_snapshot(project: dict) -> dict:
    risks = []
    if project.get("course_like_risk", {}).get("is_course_like"):
        risks.append("course_like")
    if project.get("duplicate_resume_risk"):
        risks.append("duplicate_resume")
    if project.get("memory_penalty", {}).get("previously_recommended"):
        risks.append("previously_recommended")
    return {
        "name": project.get("full_name") or project.get("name"),
        "score": project.get("final_score", 0),
        "covered_gaps": project.get("covered_skill_gaps", []),
        "risks": risks,
    }


def _validate_decision(value: Any) -> tuple[SupervisorDecision | None, str | None]:
    try:
        return SupervisorDecision.model_validate(value), None
    except ValidationError as exc:
        return None, str(exc)


def _guardrail_error(decision: SupervisorDecision, state: CareerAgentState) -> str | None:
    action = decision.next_action
    if action not in SUPERVISOR_ACTIONS:
        return f"Invalid supervisor action: {action}"
    if decision.confidence < MIN_SUPERVISOR_CONFIDENCE:
        return f"Supervisor confidence below threshold: {decision.confidence}"
    if action == "FINAL_REPORT":
        return None
    has_profile = bool(state.get("user_profile"))
    has_jd = bool(state.get("jd_requirements"))
    if (not has_profile or not has_jd) and action != "PARSE_INFO":
        return "Cannot route beyond parsing before user_profile and jd_requirements exist."
    if action == "UPDATE_MEMORY" and not state.get("career_strategy"):
        return "Cannot update memory before career_strategy exists."
    if action == "GENERATE_CAREER_STRATEGY" and not state.get("evaluated_projects"):
        if state.get("quality_flags", {}).get("github_error"):
            return None
        strategy_instruction = decision.agent_instructions.get("career_strategy", {})
        preferred = strategy_instruction.get("preferred_decision")
        mode = str(strategy_instruction.get("strategy_mode", ""))
        if preferred != "upgrade_existing_project" and "existing" not in mode:
            return "Cannot generate GitHub project strategy without evaluated_projects or existing-project instruction."
    return None


def _normalized_instructions(decision: SupervisorDecision, state: CareerAgentState) -> dict:
    instructions = dict(decision.agent_instructions or {})
    search = state.get("quality_flags", {}).get("project_search", {})
    if (
        decision.next_action == "GENERATE_CAREER_STRATEGY"
        and search.get("is_low_quality")
    ):
        career_instruction = dict(instructions.get("career_strategy", {}))
        risks = list(career_instruction.get("must_address_risks", []))
        for flag in search.get("flags", []):
            if flag not in risks:
                risks.append(flag)
        career_instruction["must_address_risks"] = risks
        career_instruction.setdefault("strategy_mode", "use_best_available_with_risk_disclosure")
        instructions["career_strategy"] = career_instruction
    return instructions


def _append_supervisor_trace(state: CareerAgentState, trace_entry: dict) -> None:
    state["quality_flags"].setdefault("supervisor_decision_trace", []).append(trace_entry)


def _trace_entry(
    *,
    final_action: str,
    source: str,
    llm_action: str | None = None,
    decision_failure_reason: str | None = None,
    qwen_ok: bool | None = None,
    raw_decision: Any = None,
    decision: SupervisorDecision | None = None,
    agent_instructions: dict | None = None,
    context: dict | None = None,
) -> dict:
    decision_dump = decision.model_dump() if decision else None
    return {
        "source": source,
        "mode": SUPERVISOR_MODE,
        "qwen_ok": qwen_ok,
        "llm_action": llm_action,
        "final_action": final_action,
        "confidence": decision.confidence if decision else None,
        "reason": decision.reason if decision else None,
        "risk_flags": decision.risk_flags if decision else [],
        "expected_state_change": decision.expected_state_change if decision else None,
        "decision_failure_reason": decision_failure_reason,
        "agent_instructions": agent_instructions if agent_instructions is not None else (decision.agent_instructions if decision else {}),
        "raw_decision": raw_decision or decision_dump,
        "context_summary": _trace_context_summary(context or {}),
    }


def _trace_context_summary(context: dict) -> dict:
    return {
        "state_completeness": context.get("state_completeness", {}),
        "project_search_summary": context.get("project_search_summary", {}),
        "strategy_summary": context.get("strategy_summary", {}),
    }


def route_next_action(state: CareerAgentState) -> str:
    """Map supervisor action strings to graph node names."""
    action = state.get("next_action", "FINAL_REPORT")
    logger.debug("  [ROUTE_NEXT_ACTION] Routing action: %s", action)
    
    if action not in SUPERVISOR_ACTIONS:
        logger.warning("  [ROUTE_NEXT_ACTION] Unknown action '%s', routing to final_report", action)
        return "final_report"
    
    route_map = {
        "PARSE_INFO": "info_parser",
        "SEARCH_AND_EVALUATE_PROJECTS": "project_agent",
        "GENERATE_CAREER_STRATEGY": "career_strategy",
        "UPDATE_MEMORY": "memory_update",
        "FINAL_REPORT": "final_report",
    }
    node_name = route_map[action]
    logger.debug("  [ROUTE_NEXT_ACTION] -> Routing to node: %s", node_name)
    return node_name
