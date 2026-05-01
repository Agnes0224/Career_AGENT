"""Graph nodes for loading and updating persistent memory."""

from __future__ import annotations

import logging

from core.schema import CareerAgentState, add_message, ensure_state_defaults
from storage.memory_store import MemoryStore

logger = logging.getLogger(__name__)


def load_memory_node(state: CareerAgentState) -> CareerAgentState:
    """Load SQLite memory before the supervisor starts routing."""
    logger.debug("=" * 60)
    logger.debug("ENTERING load_memory_node")
    ensure_state_defaults(state)
    state["memory_context"] = MemoryStore().load_context()
    logger.info("MEMORY loaded")
    logger.debug("COMPLETED load_memory_node - Memory context loaded")
    logger.debug("=" * 60)
    return add_message(state, "memory", "Loaded recommendation, feedback, filtering, and preference memory.")


def memory_update_node(state: CareerAgentState) -> CareerAgentState:
    """Persist recommendations and optional user feedback after strategy generation."""
    logger.debug("=" * 60)
    logger.debug("ENTERING memory_update_node")
    ensure_state_defaults(state)
    store = MemoryStore()
    recommendations = state.get("evaluated_projects", [])[:5]
    target_role = state.get("target_role", "")
    logger.debug("  Saving %d recommendations for role: %s", len(recommendations), target_role)
    store.save_recommendations(recommendations, target_role)
    
    feedback = state.get("user_feedback")
    if feedback and feedback.get("repo_url") and feedback.get("feedback_type"):
        logger.debug("  Saving user feedback for repo: %s", feedback.get("repo_url"))
        store.save_feedback(feedback["repo_url"], feedback["feedback_type"], feedback)
    
    state["quality_flags"]["memory_updated"] = True
    logger.info("MEMORY updated: saved_recommendations=%d", len(recommendations))
    logger.debug("COMPLETED memory_update_node")
    logger.debug("=" * 60)
    return add_message(state, "memory", f"Saved {len(recommendations)} recommendations to SQLite memory.")
