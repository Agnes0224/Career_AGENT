"""InfoParserAgent: LLM-only structured resume/JD parser."""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.schema import CareerAgentState, add_message, ensure_state_defaults
from tools.llm_tool import call_qwen_json, qwen_status
from tools.resume_tool import compute_skill_gaps, compute_skill_priorities

logger = logging.getLogger(__name__)

RESUME_PARSE_MAX_TOKENS = 5000


class ParsedSkill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    category: str = ""
    evidence: list[str] = []
    proficiency_signal: str = ""
    source_project: str = ""


class ParsedProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    role: str = ""
    problem: str = ""
    technical_stack: list[str] = []
    agent_patterns: list[str] = []
    responsibilities: list[str] = []
    achievements: list[str] = []
    metrics: list[str] = []
    difficulty: list[str] = []
    skills_demonstrated: list[str] = []
    maturity: str = ""
    resume_value: str = ""


class ParsedUserProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills: list[ParsedSkill] = []
    projects: list[ParsedProject] = []
    profile_summary: str = ""
    experience_signals: dict[str, Any] = {}
    parse_quality: dict[str, Any] = {}
    raw_length: int = 0


class ParsedRequirementSkill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skill: str
    category: str = ""
    frequency: float = Field(ge=0, le=1)
    importance: str = "supporting"
    evidence: list[str] = []
    role_relevance: str = ""
    count: int = 0


class ParsedJDRequirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_jds: int = 0
    required_skills: list[ParsedRequirementSkill] = []
    responsibility_patterns: list[str] = []
    preferred_project_signals: list[str] = []
    top_skills: list[str] = []


class InfoParserOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_profile: ParsedUserProfile
    jd_requirements: ParsedJDRequirements


def _info_parser_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "info_parser_output",
            "strict": True,
            "schema": InfoParserOutput.model_json_schema(),
        },
    }


def info_parser_agent(state: CareerAgentState) -> CareerAgentState:
    """Update CareerAgentState with structured user profile, JD requirements, and gaps."""
    logger.debug("=" * 60)
    logger.debug("ENTERING info_parser_agent")
    ensure_state_defaults(state)
    state["quality_flags"]["qwen"] = qwen_status()
    state["quality_flags"]["resume_parser_mode"] = "llm_only"
    state["quality_flags"]["resume_parser_fallback_used"] = False
    resume_metadata = state.get("resume_input_metadata", {})
    extraction_notes = []
    if resume_metadata.get("input_type") == "pdf":
        extraction_notes.extend(
            [
                "The resume text was extracted from a PDF and may contain layout artifacts.",
                "Infer sections and project boundaries carefully from context.",
                "Handle Chinese and English mixed text.",
            ]
        )
    if resume_metadata.get("extraction_warning"):
        extraction_notes.append(str(resume_metadata["extraction_warning"]))

    result = call_qwen_json(
        "info_parser_structured_resume_jd",
        (
            "You are InfoParserAgent. Parse the resume and job descriptions into a "
            "strict structured candidate profile and role requirements. Extract Chinese "
            "and English projects, infer skills from evidence, and keep evidence concise. "
            "Do not use a fixed keyword list."
        ),
        {
            "resume_text": state.get("resume_text", ""),
            "resume_input_metadata": resume_metadata,
            "extraction_notes": extraction_notes,
            "jd_texts": state.get("jd_texts", []),
            "target_role": state.get("target_role", ""),
            "schema_intent": {
                "user_profile_projects": "full project portraits for future comparison against GitHub projects",
                "jd_required_skills": "normalized role skill requirements with frequency and importance",
            },
        },
        max_tokens=RESUME_PARSE_MAX_TOKENS,
        response_format=_info_parser_response_format(),
    )

    if not result.ok or not result.data:
        return _record_parse_failure(state, result.error or "Qwen returned no parser data.")

    try:
        parsed = InfoParserOutput.model_validate(result.data)
    except ValidationError as exc:
        return _record_parse_failure(state, f"InfoParser schema validation failed: {exc}")

    user_profile = parsed.user_profile.model_dump()
    user_profile["raw_length"] = len(state.get("resume_text", ""))
    jd_requirements = parsed.jd_requirements.model_dump()
    jd_requirements["total_jds"] = len(state.get("jd_texts", []))
    if not jd_requirements.get("top_skills"):
        jd_requirements["top_skills"] = [item["skill"] for item in jd_requirements.get("required_skills", [])[:12]]
    skill_priorities = compute_skill_priorities(user_profile, jd_requirements)
    skill_gaps = [item for item in skill_priorities if item.get("priority_type") == "missing"]

    state["user_profile"] = user_profile
    state["jd_requirements"] = jd_requirements
    state["skill_priorities"] = skill_priorities
    state["skill_gaps"] = skill_gaps
    state["quality_flags"]["info_parsed"] = True
    state["quality_flags"]["info_parse_error"] = None
    state["quality_flags"]["has_skill_gaps"] = bool(skill_gaps)
    state["quality_flags"]["resume_project_count"] = len(user_profile.get("projects", []))
    state["quality_flags"]["resume_skill_count"] = len(user_profile.get("skills", []))

    logger.info(
        "INFO_PARSER completed: skills=%d, projects=%d, skill_gaps=%d",
        len(user_profile.get("skills", [])),
        len(user_profile.get("projects", [])),
        len(skill_priorities),
    )
    logger.debug("COMPLETED info_parser_agent - Found %d skill priorities", len(skill_priorities))
    logger.debug("=" * 60)
    return add_message(
        state,
        "info_parser",
        f"LLM parsed profile with {len(user_profile.get('projects', []))} projects and {len(skill_priorities)} skill priorities.",
    )


def _record_parse_failure(state: CareerAgentState, reason: str) -> CareerAgentState:
    state["user_profile"] = {}
    state["jd_requirements"] = {}
    state["skill_priorities"] = []
    state["skill_gaps"] = []
    state["quality_flags"]["info_parsed"] = False
    state["quality_flags"]["info_parse_error"] = reason
    state["quality_flags"]["has_skill_gaps"] = False
    state["quality_flags"]["resume_project_count"] = 0
    state["quality_flags"]["resume_skill_count"] = 0
    logger.error("INFO_PARSER failed: %s", reason)
    return add_message(state, "info_parser", f"LLM info parsing failed: {reason}")
