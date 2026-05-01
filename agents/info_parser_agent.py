"""InfoParserAgent: parses resume/JDs and computes skill gaps."""

from __future__ import annotations

import logging

from core.schema import CareerAgentState, add_message, ensure_state_defaults
from tools.resume_tool import compute_skill_gaps, parse_job_descriptions, parse_resume

logger = logging.getLogger(__name__)


def info_parser_agent(state: CareerAgentState) -> CareerAgentState:
    """Update CareerAgentState with user profile, JD requirements, and skill gaps."""
    logger.debug("=" * 60)
    logger.debug("ENTERING info_parser_agent")
    ensure_state_defaults(state)
    
    logger.debug("  Parsing resume...")
    user_profile = parse_resume(state.get("resume_text", ""))
    logger.debug("  Parsed user profile: %d skills, %d experiences", 
                len(user_profile.get("skills", [])), len(user_profile.get("experience", [])))
    
    logger.debug("  Parsing job descriptions...")
    jd_requirements = parse_job_descriptions(state.get("jd_texts", []))
    logger.debug("  Parsed JD requirements: %d required skills", len(jd_requirements.get("required_skills", [])))
    
    logger.debug("  Computing skill gaps...")
    skill_gaps = compute_skill_gaps(user_profile, jd_requirements)
    logger.debug("  Found %d skill gaps", len(skill_gaps))

    state["user_profile"] = user_profile
    state["jd_requirements"] = jd_requirements
    state["skill_gaps"] = skill_gaps
    state["quality_flags"]["info_parsed"] = bool(user_profile.get("skills") or jd_requirements.get("required_skills"))
    state["quality_flags"]["has_skill_gaps"] = bool(skill_gaps)
    
    logger.info("INFO_PARSER completed: skills=%d, skill_gaps=%d", len(user_profile.get("skills", [])), len(skill_gaps))
    logger.debug("COMPLETED info_parser_agent - Found %d skill gaps", len(skill_gaps))
    logger.debug("=" * 60)
    return add_message(state, "info_parser", f"Parsed profile and found {len(skill_gaps)} prioritized skill gaps.")
