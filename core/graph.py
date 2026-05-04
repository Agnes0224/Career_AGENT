"""LangGraph supervisor-controlled state machine."""

from __future__ import annotations

import logging

from langgraph.graph import END, START, StateGraph

from agents.career_strategy_agent import career_strategy_agent
from agents.info_parser_agent import info_parser_agent
from agents.project_agent import project_agent
from core.memory import load_memory_node, memory_update_node
from core.schema import CareerAgentState, add_message, ensure_state_defaults
from core.supervisor import route_next_action, supervisor_node

logger = logging.getLogger(__name__)


def final_report_node(state: CareerAgentState) -> CareerAgentState:
    """Build a structured final report from the latest graph state."""
    logger.debug("ENTERING final_report_node")
    ensure_state_defaults(state)
    state["final_report"] = {
        "target_role": state.get("target_role"),
        "resume_input_metadata": state.get("resume_input_metadata", {}),
        "user_profile": state.get("user_profile", {}),
        "jd_requirements": state.get("jd_requirements", {}),
        "skill_priorities": state.get("skill_priorities", []),
        "skill_gaps": state.get("skill_gaps", []),
        "top_projects": state.get("evaluated_projects", [])[:5],
        "career_strategy": state.get("career_strategy", {}),
        "quality_flags": state.get("quality_flags", {}),
        "messages": state.get("messages", []),
    }
    logger.debug("COMPLETED final_report_node - report assembled with %d messages", len(state.get("messages", [])))
    return add_message(state, "final_report", "Final report assembled.")


def build_graph():
    """Create the graph: START -> load_memory -> supervisor -> agent -> supervisor ... -> final_report."""
    graph = StateGraph(CareerAgentState)
    graph.add_node("load_memory", load_memory_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("info_parser", info_parser_agent)
    graph.add_node("project_agent", project_agent)
    graph.add_node("career_strategy", career_strategy_agent)
    graph.add_node("memory_update", memory_update_node)
    graph.add_node("final_report", final_report_node)

    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_next_action,
        {
            "info_parser": "info_parser",
            "project_agent": "project_agent",
            "career_strategy": "career_strategy",
            "memory_update": "memory_update",
            "final_report": "final_report",
        },
    )
    graph.add_edge("info_parser", "supervisor")
    graph.add_edge("project_agent", "supervisor")
    graph.add_edge("career_strategy", "supervisor")
    graph.add_edge("memory_update", "supervisor")
    graph.add_edge("final_report", END)
    return graph.compile()


def run_career_agent(initial_state: CareerAgentState) -> CareerAgentState:
    """Run the compiled LangGraph workflow."""
    logger.info("START Career Agent Workflow")
    logger.debug("Target role: %s", initial_state.get("target_role", "N/A"))
    
    ensure_state_defaults(initial_state)
    app = build_graph()
    result = app.invoke(initial_state)
    
    logger.info("COMPLETED Career Agent Workflow")
    return result
