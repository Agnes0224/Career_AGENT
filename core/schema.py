"""Shared state schema and constants for the Career Agent graph."""

from __future__ import annotations

from typing import TypedDict


SUPERVISOR_ACTIONS = [
    "PARSE_INFO",
    "SEARCH_AND_EVALUATE_PROJECTS",
    "GENERATE_CAREER_STRATEGY",
    "UPDATE_MEMORY",
    "FINAL_REPORT",
]


class CareerAgentState(TypedDict, total=False):
    # raw inputs
    resume_text: str
    resume_input_metadata: dict
    jd_texts: list[str]
    target_role: str

    # memory
    memory_context: dict
    user_feedback: dict | None

    # parsed info
    user_profile: dict
    jd_requirements: dict
    skill_priorities: list[dict]
    skill_gaps: list[dict]

    # github projects
    github_queries: list[str]
    candidate_projects: list[dict]
    evaluated_projects: list[dict]

    # strategy
    career_strategy: dict
    final_report: dict

    # control
    quality_flags: dict
    retry_count: dict
    next_action: str
    agent_instructions: dict
    messages: list[dict]


def ensure_state_defaults(state: CareerAgentState) -> CareerAgentState:
    """Populate optional control fields so nodes can update state safely."""
    state.setdefault("memory_context", {})
    state.setdefault("resume_input_metadata", {})
    state.setdefault("user_feedback", None)
    state.setdefault("quality_flags", {})
    state.setdefault("retry_count", {})
    state.setdefault("agent_instructions", {})
    state.setdefault("messages", [])
    state.setdefault("github_queries", [])
    state.setdefault("candidate_projects", [])
    state.setdefault("evaluated_projects", [])
    state.setdefault("skill_priorities", [])
    state.setdefault("skill_gaps", [])
    return state


def add_message(state: CareerAgentState, role: str, content: str) -> CareerAgentState:
    """Append a compact trace message to the shared graph state."""
    ensure_state_defaults(state)
    state["messages"].append({"role": role, "content": content})
    return state
