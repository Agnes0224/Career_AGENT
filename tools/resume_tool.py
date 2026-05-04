"""Deterministic parsing helpers for resumes and job descriptions."""

from __future__ import annotations

import re
from collections import Counter

from tools.skill_normalizer import canonicalize_skill, normalize_skill_label


SKILL_KEYWORDS = [
    "python",
    "langchain",
    "langgraph",
    "llm",
    "rag",
    "retrieval",
    "agents",
    "multi-agent",
    "openai",
    "transformers",
    "pytorch",
    "tensorflow",
    "fastapi",
    "streamlit",
    "sql",
    "sqlite",
    "postgres",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "github",
    "api",
    "evaluation",
    "prompt engineering",
    "vector database",
    "chromadb",
    "faiss",
    "mlops",
    "testing",
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_skills(text: str) -> list[str]:
    """Extract known AI/engineering skills using deterministic keyword matching."""
    normalized = _normalize(text)
    found = []
    for skill in SKILL_KEYWORDS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))


def extract_projects(text: str) -> list[dict]:
    """Extract resume project-like lines as lightweight structured records."""
    projects = []
    for line in text.splitlines():
        clean = line.strip(" -\t")
        if not clean:
            continue
        if re.search(r"\b(project|built|developed|implemented|github|repo|system)\b", clean, re.I):
            projects.append(
                {
                    "name": clean[:80],
                    "summary": clean,
                    "skills": extract_skills(clean),
                }
            )
    return projects[:10]


def parse_resume(resume_text: str) -> dict:
    """Parse raw resume text into a deterministic first-version user profile."""
    return {
        "skills": extract_skills(resume_text),
        "projects": extract_projects(resume_text),
        "raw_length": len(resume_text),
        "experience_signals": {
            "has_agent_project": bool(re.search(r"\bagent|langgraph|langchain\b", resume_text, re.I)),
            "has_deployment": bool(re.search(r"\bdeploy|docker|cloud|aws|azure|gcp\b", resume_text, re.I)),
            "has_evaluation": bool(re.search(r"\bevaluation|benchmark|metric|test\b", resume_text, re.I)),
        },
    }


def parse_job_descriptions(jd_texts: list[str]) -> dict:
    """Aggregate 10-30 job descriptions into role requirement statistics."""
    skills_by_jd = [extract_skills(text) for text in jd_texts]
    counter: Counter[str] = Counter(skill for skills in skills_by_jd for skill in skills)
    total = max(len(jd_texts), 1)
    required = [
        {
            "skill": skill,
            "count": count,
            "frequency": round(count / total, 3),
            "importance": "core" if count / total >= 0.35 else "supporting",
        }
        for skill, count in counter.most_common()
    ]
    return {
        "total_jds": len(jd_texts),
        "required_skills": required,
        "top_skills": [item["skill"] for item in required[:12]],
    }


IMPORTANCE_MULTIPLIERS = {"core": 1.25, "supporting": 1.0}
RESUME_NEED_MULTIPLIERS = {
    "missing": 1.0,
    "present_weak": 0.75,
    "present_moderate": 0.45,
    "present_strong": 0.15,
}


def compute_skill_priorities(user_profile: dict, jd_requirements: dict) -> list[dict]:
    """Rank JD skills by role demand and resume evidence strength."""
    priorities = []
    jd_skills = _aggregate_jd_required_skills(jd_requirements)
    resume_index = _build_resume_skill_index(user_profile)
    for item in jd_skills:
        skill = item["display_name"]
        evidence = resume_index.get(item["normalized_key"], {"status": "missing", "evidence": []})
        resume_status = evidence["status"]
        priority_type = "missing" if resume_status == "missing" else (
            "maintain_strength" if resume_status == "present_strong" else "needs_depth"
        )
        frequency = float(item.get("frequency", 0) or 0)
        importance = item.get("importance", "supporting")
        jd_weight = frequency * IMPORTANCE_MULTIPLIERS.get(importance, 1.0)
        priority_score = jd_weight * RESUME_NEED_MULTIPLIERS.get(resume_status, 1.0)
        priorities.append(
            {
                "skill": skill,
                "canonical_skill": item["canonical_skill"],
                "display_name": item["display_name"],
                "aliases_matched": item.get("aliases_matched", []),
                "query_terms": item.get("query_terms", []),
                "category": item.get("category", ""),
                "jd_frequency": frequency,
                "jd_importance": importance,
                "resume_status": resume_status,
                "priority_type": priority_type,
                "priority_score": round(priority_score, 3),
                "resume_evidence": evidence["evidence"][:5],
                "jd_evidence": item.get("evidence", []),
                "recommended_project_focus": _recommended_project_focus(skill, resume_status, item),
                "reason": _priority_reason(skill, frequency, importance, resume_status),
                # Compatibility keys for old consumers/tests.
                "frequency": frequency,
                "importance": importance,
                "priority": round(priority_score, 3),
                "evidence": item.get("evidence", []),
            }
        )
    return sorted(priorities, key=lambda x: x["priority_score"], reverse=True)


def compute_skill_gaps(user_profile: dict, jd_requirements: dict) -> list[dict]:
    """Return strictly missing JD-required skills for backward-compatible consumers."""
    return [
        item
        for item in compute_skill_priorities(user_profile, jd_requirements)
        if item.get("priority_type") == "missing"
    ]


def _build_resume_skill_index(user_profile: dict) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for skill in user_profile.get("skills", []):
        canonical = canonicalize_skill(skill)
        key = canonical.get("normalized_key")
        if not key or key == "unknown":
            continue
        evidence = []
        if isinstance(skill, dict):
            evidence.extend(skill.get("evidence", []))
            if skill.get("source_project"):
                evidence.append(f"Listed from project: {skill['source_project']}")
        _merge_skill_evidence(index, key, "present_weak", evidence or ["Listed in resume skills."])

    for project in user_profile.get("projects", []):
        project_name = project.get("name", "resume project")
        project_skills = []
        for key in ("technical_stack", "skills_demonstrated", "agent_patterns"):
            project_skills.extend(project.get(key, []) or [])
        project_strength = _project_skill_status(project)
        for skill in project_skills:
            canonical = canonicalize_skill(skill)
            normalized_key = canonical.get("normalized_key")
            if not normalized_key or normalized_key == "unknown":
                continue
            evidence = [f"Used in project {project_name}."]
            for key in ("achievements", "metrics", "difficulty", "responsibilities"):
                for item in (project.get(key, []) or [])[:2]:
                    evidence.append(str(item))
            _merge_skill_evidence(index, normalized_key, project_strength, evidence)
    return index


def _aggregate_jd_required_skills(jd_requirements: dict) -> list[dict]:
    grouped: dict[str, dict] = {}
    for item in jd_requirements.get("required_skills", []):
        skill = _skill_value(item, "skill") or _skill_value(item, "name")
        if not skill:
            continue
        canonical = canonicalize_skill(skill)
        key = canonical.get("normalized_key")
        if not key or key == "unknown":
            continue
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = {
                "canonical_skill": canonical["canonical_skill"],
                "display_name": canonical["display_name"],
                "normalized_key": key,
                "aliases_matched": list(canonical.get("aliases_matched", [])),
                "query_terms": list(canonical.get("query_terms", [])),
                "category": item.get("category") or canonical.get("category", ""),
                "frequency": float(item.get("frequency", 0) or 0),
                "importance": item.get("importance", "supporting"),
                "evidence": list(item.get("evidence", []) or []),
            }
            continue
        existing["frequency"] = min(1.0, existing["frequency"] + float(item.get("frequency", 0) or 0))
        if item.get("importance") == "core":
            existing["importance"] = "core"
        if item.get("category") and not existing.get("category"):
            existing["category"] = item.get("category")
        _extend_unique(existing["aliases_matched"], canonical.get("aliases_matched", []))
        _extend_unique(existing["query_terms"], canonical.get("query_terms", []))
        _extend_unique(existing["evidence"], item.get("evidence", []) or [])
    return list(grouped.values())


def _merge_skill_evidence(index: dict, normalized: str, status: str, evidence: list[str]) -> None:
    current = index.get(normalized)
    if current is None:
        index[normalized] = {"status": status, "evidence": list(evidence)}
        return
    if _status_rank(status) > _status_rank(current["status"]):
        current["status"] = status
    current["evidence"].extend(item for item in evidence if item not in current["evidence"])


def _project_skill_status(project: dict) -> str:
    achievements = project.get("achievements", []) or []
    metrics = project.get("metrics", []) or []
    difficulty = project.get("difficulty", []) or []
    responsibilities = project.get("responsibilities", []) or []
    if achievements and (metrics or difficulty or responsibilities):
        return "present_strong"
    if responsibilities or achievements or difficulty:
        return "present_moderate"
    return "present_weak"


def _status_rank(status: str) -> int:
    return {
        "missing": 0,
        "present_weak": 1,
        "present_moderate": 2,
        "present_strong": 3,
    }.get(status, 0)


def _recommended_project_focus(skill: str, resume_status: str, item: dict) -> list[str]:
    if resume_status == "missing":
        return [f"Add hands-on {skill} implementation", "Document setup and tests"]
    if resume_status == "present_weak":
        return [f"Deepen {skill} beyond mention/demo", "Add evaluation evidence", "Show implementation tradeoffs"]
    if resume_status == "present_moderate":
        return [f"Make {skill} defensible", "Add metrics or benchmarks", "Document failure modes"]
    return [f"Maintain strong {skill} evidence", "Use as differentiating support skill"]


def _priority_reason(skill: str, frequency: float, importance: str, resume_status: str) -> str:
    if resume_status == "missing":
        return f"{skill} appears in target JDs but is not evidenced in the resume."
    if resume_status == "present_weak":
        return f"{skill} appears in target JDs and is present only weakly in the resume, so it needs deeper project evidence."
    if resume_status == "present_moderate":
        return f"{skill} appears in target JDs and has some resume evidence, but would benefit from stronger outcomes or metrics."
    return f"{skill} appears in target JDs and has strong resume evidence; keep it visible while prioritizing weaker targets."


def _skill_value(value, key: str) -> str:
    if isinstance(value, dict):
        return str(value.get(key, "") or "").strip()
    if isinstance(value, str) and key in {"skill", "name"}:
        return value.strip()
    return ""


def _normalize_skill_name(value) -> str:
    return normalize_skill_label(value)


def _extend_unique(target: list, items: list) -> None:
    for item in items:
        if item and item not in target:
            target.append(item)
