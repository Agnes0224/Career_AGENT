"""Rule-based supervisor for selecting the next graph action."""

from __future__ import annotations

import logging

from core.config import MAX_AGENT_RETRIES
from core.schema import CareerAgentState, SUPERVISOR_ACTIONS, add_message, ensure_state_defaults

logger = logging.getLogger(__name__)


def supervisor_node(state: CareerAgentState) -> CareerAgentState:
    """Choose the next action using state completeness, flags, retries, and memory."""
    logger.debug("SUPERVISOR_NODE: Evaluating current state")
    ensure_state_defaults(state)
    action = decide_next_action(state)
    state["next_action"] = action
    logger.info("SUPERVISOR -> %s", action)
    logger.debug("SUPERVISOR_NODE: Decided action = %s", action)
    logger.debug("-" * 60)
    return add_message(state, "supervisor", f"Next action: {action}.")


def decide_next_action(state: CareerAgentState) -> str:
    """Fixed-action-space supervisor policy."""
    logger.debug("  [DECIDE_NEXT_ACTION] Starting decision logic...")
    quality = state.get("quality_flags", {})
    retries = state.get("retry_count", {})
    
    # Check if user profile and JD requirements are parsed
    has_user_profile = bool(state.get("user_profile"))
    has_jd_requirements = bool(state.get("jd_requirements"))
    logger.debug("  [DECIDE_NEXT_ACTION] has_user_profile=%s, has_jd_requirements=%s", has_user_profile, has_jd_requirements)
    
    if not has_user_profile or not has_jd_requirements:
        logger.debug("  [DECIDE_NEXT_ACTION] -> PARSE_INFO (missing user_profile or jd_requirements)")
        return "PARSE_INFO"

    # Check if projects have been evaluated
    has_evaluated_projects = bool(state.get("evaluated_projects"))
    logger.debug("  [DECIDE_NEXT_ACTION] has_evaluated_projects=%s", has_evaluated_projects)
    
    if not has_evaluated_projects:
        github_error = quality.get("github_error")
        if github_error:
            logger.debug("  [DECIDE_NEXT_ACTION] GitHub error detected: %s", github_error)
            logger.debug("  [DECIDE_NEXT_ACTION] -> FINAL_REPORT (github_error)")
            return "FINAL_REPORT"
        if quality.get("project_agent_exhausted"):
            logger.debug("  [DECIDE_NEXT_ACTION] -> FINAL_REPORT (project_agent_exhausted without usable projects)")
            return "FINAL_REPORT"
        logger.debug("  [DECIDE_NEXT_ACTION] -> SEARCH_AND_EVALUATE_PROJECTS")
        return "SEARCH_AND_EVALUATE_PROJECTS"

    # ProjectAgent owns bounded search refinement internally. The supervisor does
    # not repeat low-quality GitHub searches after the internal loop is exhausted.
    search_quality = quality.get("project_search", {})
    is_low_quality = search_quality.get("is_low_quality", False)
    project_exhausted = quality.get("project_agent_exhausted", False)
    logger.debug(
        "  [DECIDE_NEXT_ACTION] project_search.is_low_quality=%s, project_agent_exhausted=%s",
        is_low_quality,
        project_exhausted,
    )

    # Check if career strategy has been generated
    has_career_strategy = bool(state.get("career_strategy"))
    logger.debug("  [DECIDE_NEXT_ACTION] has_career_strategy=%s", has_career_strategy)
    
    if not has_career_strategy:
        strategy_retries = retries.get("career_strategy", 0)
        logger.debug("  [DECIDE_NEXT_ACTION] career_strategy retries=%d/%d", strategy_retries, MAX_AGENT_RETRIES)
        if strategy_retries > MAX_AGENT_RETRIES:
            logger.debug("  [DECIDE_NEXT_ACTION] -> FINAL_REPORT (max retries exceeded)")
            return "FINAL_REPORT"
        logger.debug("  [DECIDE_NEXT_ACTION] -> GENERATE_CAREER_STRATEGY")
        return "GENERATE_CAREER_STRATEGY"

    # Check if memory needs updating
    memory_updated = quality.get("memory_updated", False)
    logger.debug("  [DECIDE_NEXT_ACTION] memory_updated=%s", memory_updated)
    
    if not memory_updated:
        logger.debug("  [DECIDE_NEXT_ACTION] -> UPDATE_MEMORY")
        return "UPDATE_MEMORY"

    logger.debug("  [DECIDE_NEXT_ACTION] -> FINAL_REPORT (all tasks complete)")
    return "FINAL_REPORT"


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
