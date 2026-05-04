"""Repository scoring and search reflection logic."""

from __future__ import annotations

from datetime import datetime, timezone

from tools.skill_normalizer import canonicalize_skill


SCORE_WEIGHTS = {
    "skill_gap_coverage": 0.25,
    "resume_differentiation": 0.20,
    "modification_potential": 0.20,
    "feasibility": 0.15,
    "interview_defensibility": 0.15,
    "repo_quality": 0.05,
}

COURSE_RISK_TERMS = ["course", "homework", "assignment", "tutorial", "bootcamp", "lab", "starter"]


def clamp_score(value: float) -> float:
    return round(max(0.0, min(10.0, value)), 2)


def detect_course_like_risk(project: dict) -> dict:
    """Detect whether a repo looks like a class, tutorial, or toy project."""
    text = " ".join(
        [
            project.get("name", ""),
            project.get("description") or "",
            project.get("readme", "")[:1500],
        ]
    ).lower()
    matched = [term for term in COURSE_RISK_TERMS if term in text]
    return {
        "is_course_like": bool(matched),
        "signals": matched,
        "risk_level": "high" if len(matched) >= 2 else "medium" if matched else "low",
    }


def _days_since(date_text: str | None) -> int | None:
    if not date_text:
        return None
    try:
        parsed = datetime.fromisoformat(date_text.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - parsed).days
    except ValueError:
        return None


def evaluate_project(project: dict, skill_gaps: list[dict], user_profile: dict, memory_context: dict | None = None) -> dict:
    """Evaluate one GitHub project against role gaps and resume differentiation."""
    memory_context = memory_context or {}
    gap_skills = [_skill_display_name(gap) for gap in skill_gaps]
    text = " ".join(
        [
            project.get("name", ""),
            project.get("description") or "",
            project.get("readme", "")[:6000],
            " ".join(project.get("topics") or []),
        ]
    ).lower()
    covered = [
        _skill_display_name(gap)
        for gap in skill_gaps
        if _project_covers_skill(text, gap)
    ]
    existing_project_text = " ".join(p.get("summary", "") for p in user_profile.get("projects", [])).lower()
    duplicate_resume = any(token and token in existing_project_text for token in project.get("name", "").lower().split("-"))

    stars = int(project.get("stargazers_count") or 0)
    forks = int(project.get("forks_count") or 0)
    readme_len = len(project.get("readme") or "")
    days_since_update = _days_since(project.get("updated_at"))
    course_risk = detect_course_like_risk(project)
    rejected = project.get("html_url") in set(memory_context.get("rejected_repo_urls", []))
    repeated = project.get("html_url") in set(memory_context.get("recommended_repo_urls", []))

    skill_gap_coverage = 10 * (len(covered) / max(len(gap_skills), 1))
    resume_differentiation = 7.0 + min(len(covered), 3) - (3.5 if duplicate_resume else 0) - (2 if repeated else 0)
    modification_potential = 6.0 + (1.5 if readme_len > 800 else 0) + (1 if stars < 5000 else -1)
    feasibility = 8.0 - (2 if stars > 20000 else 0) - (1.5 if readme_len > 25000 else 0)
    interview_defensibility = 5.5 + min(len(covered) * 1.2, 3.5) + (0.8 if project.get("has_readme") else -1)
    repo_quality = 4.0 + min(stars / 500, 3) + min(forks / 200, 1.5) + (1 if readme_len > 400 else -1)

    if course_risk["is_course_like"]:
        resume_differentiation -= 2.0
        interview_defensibility -= 1.5
    if rejected:
        resume_differentiation -= 4.0
    if days_since_update is not None and days_since_update > 730:
        repo_quality -= 2.0
        feasibility -= 0.8

    subscores = {
        "skill_gap_coverage": clamp_score(skill_gap_coverage),
        "resume_differentiation": clamp_score(resume_differentiation),
        "modification_potential": clamp_score(modification_potential),
        "feasibility": clamp_score(feasibility),
        "interview_defensibility": clamp_score(interview_defensibility),
        "repo_quality": clamp_score(repo_quality),
    }
    final_score = sum(subscores[key] * weight for key, weight in SCORE_WEIGHTS.items())
    evaluated = dict(project)
    evaluated.update(
        {
            "covered_skill_gaps": covered,
            "course_like_risk": course_risk,
            "duplicate_resume_risk": duplicate_resume,
            "memory_penalty": {"rejected": rejected, "previously_recommended": repeated},
            "subscores": subscores,
            "final_score": round(final_score, 2),
            "evaluation_reason": _build_reason(covered, course_risk, days_since_update, repeated, rejected),
        }
    )
    return evaluated


def _skill_display_name(skill: dict) -> str:
    return str(skill.get("display_name") or skill.get("skill") or skill.get("canonical_skill") or "").strip()


def _project_covers_skill(project_text: str, skill: dict) -> bool:
    terms = list(skill.get("query_terms", []) or [])
    terms.extend([skill.get("skill"), skill.get("canonical_skill"), skill.get("display_name")])
    if not any(terms):
        terms = canonicalize_skill(skill).get("query_terms", [])
    for term in terms:
        cleaned = str(term or "").strip().strip('"').lower()
        if cleaned and cleaned in project_text:
            return True
    return False


def apply_resume_project_comparison(evaluated_project: dict, comparison: dict) -> dict:
    """Adjust project differentiation scores using LLM resume-project comparison evidence."""
    adjusted = dict(evaluated_project)
    adjusted["resume_project_comparison"] = comparison
    subscores = dict(adjusted.get("subscores", {}))

    status = comparison.get("status", "completed")
    duplicate_risk = comparison.get("duplicate_risk", "low")
    new_skill_value = comparison.get("new_skill_value", [])
    opportunities = comparison.get("differentiation_opportunities", [])

    if status == "failed":
        subscores["resume_differentiation"] = clamp_score(subscores.get("resume_differentiation", 0) - 0.7)
    else:
        if duplicate_risk == "high":
            subscores["resume_differentiation"] = clamp_score(subscores.get("resume_differentiation", 0) - 3.0)
        elif duplicate_risk == "medium":
            subscores["resume_differentiation"] = clamp_score(subscores.get("resume_differentiation", 0) - 1.5)
        if new_skill_value:
            subscores["modification_potential"] = clamp_score(subscores.get("modification_potential", 0) + min(len(new_skill_value), 3) * 0.35)
            subscores["interview_defensibility"] = clamp_score(subscores.get("interview_defensibility", 0) + 0.5)
        if opportunities:
            subscores["resume_differentiation"] = clamp_score(subscores.get("resume_differentiation", 0) + min(len(opportunities), 3) * 0.25)

    adjusted["subscores"] = subscores
    adjusted["duplicate_resume_risk"] = duplicate_risk == "high"
    adjusted["final_score"] = round(
        sum(subscores.get(key, evaluated_project.get("subscores", {}).get(key, 0)) * weight for key, weight in SCORE_WEIGHTS.items()),
        2,
    )
    adjusted["evaluation_reason"] = adjusted.get("evaluation_reason", "")
    if status == "failed":
        adjusted["evaluation_reason"] += "; resume project comparison failed"
    elif duplicate_risk in {"medium", "high"}:
        adjusted["evaluation_reason"] += f"; {duplicate_risk} overlap with resume project"
    return adjusted


def _build_reason(covered: list[str], course_risk: dict, days_since_update: int | None, repeated: bool, rejected: bool) -> str:
    parts = []
    parts.append("covers " + (", ".join(covered) if covered else "few explicit target gaps"))
    if course_risk["is_course_like"]:
        parts.append(f"course-like signals: {', '.join(course_risk['signals'])}")
    if days_since_update is not None and days_since_update > 730:
        parts.append("repository appears stale")
    if repeated:
        parts.append("previously recommended")
    if rejected:
        parts.append("previously rejected by user")
    return "; ".join(parts)


def reflect_search_quality(evaluated_projects: list[dict], memory_context: dict | None = None) -> dict:
    """Inspect candidate quality and identify reasons to retry GitHub search."""
    memory_context = memory_context or {}
    flags: list[str] = []
    if not evaluated_projects:
        flags.append("no_projects_found")
        return {
            "is_low_quality": True,
            "retry_triggered": True,
            "quality_score": 0.0,
            "flags": flags,
            "summary": "No evaluated repositories were available.",
            "signals": {
                "stale_repo": {"count": 0, "examples": []},
                "weak_relevance": {"count": 0, "examples": []},
                "course_like": {"count": 0, "examples": []},
                "duplicate_repo": {"count": 0, "examples": []},
                "readme_quality": {"empty_count": 0, "too_large_count": 0, "examples": []},
            },
        }

    stale_count = 0
    weak_relevance_count = 0
    course_count = 0
    empty_readme_count = 0
    too_large_count = 0
    duplicate_count = 0
    signals = {
        "stale_repo": {"count": 0, "examples": []},
        "weak_relevance": {"count": 0, "examples": []},
        "course_like": {"count": 0, "examples": []},
        "duplicate_repo": {"count": 0, "examples": []},
        "readme_quality": {"empty_count": 0, "too_large_count": 0, "examples": []},
    }
    for project in evaluated_projects:
        name = project.get("full_name") or project.get("name") or project.get("html_url", "unknown")
        days = _days_since(project.get("updated_at"))
        if days is not None and days > 730:
            stale_count += 1
            signals["stale_repo"]["examples"].append(name)
        if project.get("stargazers_count", 0) > 5000 and project.get("subscores", {}).get("skill_gap_coverage", 0) < 4:
            weak_relevance_count += 1
            signals["weak_relevance"]["examples"].append(name)
        if project.get("course_like_risk", {}).get("is_course_like"):
            course_count += 1
            signals["course_like"]["examples"].append(name)
        if len(project.get("readme") or "") < 200:
            empty_readme_count += 1
            signals["readme_quality"]["examples"].append(f"{name}: sparse README")
        if len(project.get("readme") or "") > 30000 or project.get("stargazers_count", 0) > 50000:
            too_large_count += 1
            signals["readme_quality"]["examples"].append(f"{name}: too large for 1-2 weeks")
        if project.get("memory_penalty", {}).get("previously_recommended") or project.get("memory_penalty", {}).get("rejected"):
            duplicate_count += 1
            signals["duplicate_repo"]["examples"].append(name)

    total = len(evaluated_projects)
    signals["stale_repo"]["count"] = stale_count
    signals["weak_relevance"]["count"] = weak_relevance_count
    signals["course_like"]["count"] = course_count
    signals["duplicate_repo"]["count"] = duplicate_count
    signals["readme_quality"]["empty_count"] = empty_readme_count
    signals["readme_quality"]["too_large_count"] = too_large_count
    signals["readme_quality"]["count"] = empty_readme_count + too_large_count
    for signal in signals.values():
        signal["examples"] = signal["examples"][:5]

    checks = {
        "repos_too_old": stale_count / total > 0.5,
        "high_stars_poor_relevance": weak_relevance_count / total > 0.4,
        "mostly_course_assignments": course_count / total > 0.35,
        "readme_too_empty": empty_readme_count / total > 0.5,
        "too_large_for_1_2_weeks": too_large_count / total > 0.35,
        "duplicates_history_or_resume": duplicate_count / total > 0.35,
    }
    flags = [name for name, failed in checks.items() if failed]
    top_score = max(project.get("final_score", 0) for project in evaluated_projects)
    if top_score < 5.5:
        flags.append("top_score_too_low")
    avg_score = sum(project.get("final_score", 0) for project in evaluated_projects) / total
    penalty = min(len(flags) * 1.0, 4.0)
    quality_score = clamp_score((top_score * 0.65) + (avg_score * 0.35) - penalty)
    return {
        "is_low_quality": bool(flags),
        "retry_triggered": bool(flags),
        "quality_score": quality_score,
        "flags": flags,
        "summary": "Search quality acceptable." if not flags else "Search quality needs retry: " + ", ".join(flags),
        "signals": signals,
    }


def build_project_search_supervisor_signal(
    evaluated_projects: list[dict],
    reflection: dict,
    candidate_count: int,
    status: str = "completed",
) -> dict:
    """Convert project search evidence into a compact supervisor decision signal."""
    if status == "failed":
        return {
            "status": "failed",
            "quality_level": "failed",
            "candidate_count": candidate_count,
            "evaluated_count": len(evaluated_projects),
            "top_score": 0,
            "average_score": 0,
            "minimum_viable_project_found": False,
            "blocking_issues": list(reflection.get("flags", [])) or ["github_api_error"],
            "recoverable_issues": [],
            "recommended_route": "final_report_with_error",
            "top_projects_snapshot": [],
        }

    if not evaluated_projects:
        return {
            "status": status,
            "quality_level": "failed",
            "candidate_count": candidate_count,
            "evaluated_count": 0,
            "top_score": 0,
            "average_score": 0,
            "minimum_viable_project_found": False,
            "blocking_issues": list(reflection.get("flags", [])) or ["no_projects_found"],
            "recoverable_issues": [],
            "recommended_route": "retry_search",
            "top_projects_snapshot": [],
        }

    top_score = max(project.get("final_score", 0) for project in evaluated_projects)
    average_score = sum(project.get("final_score", 0) for project in evaluated_projects) / len(evaluated_projects)
    flags = list(reflection.get("flags", []))
    blocking = [flag for flag in flags if flag in {"no_projects_found", "readme_too_empty", "top_score_too_low"}]
    recoverable = [flag for flag in flags if flag not in set(blocking)]
    if evaluated_projects and all(
        project.get("resume_project_comparison", {}).get("status") == "failed"
        for project in evaluated_projects
    ):
        recoverable.append("resume_project_comparison_failed")
    minimum_viable = top_score >= 6.0 and "top_score_too_low" not in flags

    if reflection.get("quality_score", 0) >= 8 and top_score >= 7.5 and not flags:
        quality_level = "excellent"
        recommended_route = "proceed_with_risk_disclosure"
    elif not flags and minimum_viable:
        quality_level = "acceptable"
        recommended_route = "proceed_with_risk_disclosure"
    elif minimum_viable:
        quality_level = "usable_with_risks"
        recommended_route = "proceed_with_risk_disclosure"
    else:
        quality_level = "poor_retryable"
        recommended_route = "retry_search"

    return {
        "status": status,
        "quality_level": quality_level,
        "candidate_count": candidate_count,
        "evaluated_count": len(evaluated_projects),
        "top_score": round(top_score, 2),
        "average_score": round(average_score, 2),
        "minimum_viable_project_found": minimum_viable,
        "blocking_issues": blocking,
        "recoverable_issues": recoverable,
        "recommended_route": recommended_route,
        "top_projects_snapshot": [_supervisor_project_snapshot(project) for project in evaluated_projects[:3]],
    }


def _supervisor_project_snapshot(project: dict) -> dict:
    risks = []
    if project.get("course_like_risk", {}).get("is_course_like"):
        risks.append("course_like")
    if project.get("duplicate_resume_risk"):
        risks.append("duplicate_resume")
    memory_penalty = project.get("memory_penalty", {})
    if memory_penalty.get("previously_recommended"):
        risks.append("previously_recommended")
    if memory_penalty.get("rejected"):
        risks.append("previously_rejected")
    if "repository appears stale" in project.get("evaluation_reason", ""):
        risks.append("stale_repo")
    return {
        "name": project.get("full_name") or project.get("name"),
        "score": project.get("final_score", 0),
        "covered_gaps": project.get("covered_skill_gaps", []),
        "risks": risks,
    }
