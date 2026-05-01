"""Deterministic parsing helpers for resumes and job descriptions."""

from __future__ import annotations

import re
from collections import Counter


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


def compute_skill_gaps(user_profile: dict, jd_requirements: dict) -> list[dict]:
    """Compare resume skills with aggregated JD skills and rank missing areas."""
    user_skills = set(user_profile.get("skills", []))
    gaps = []
    for item in jd_requirements.get("required_skills", []):
        skill = item["skill"]
        if skill not in user_skills:
            priority = item["frequency"] * (1.25 if item["importance"] == "core" else 1.0)
            gaps.append(
                {
                    "skill": skill,
                    "frequency": item["frequency"],
                    "importance": item["importance"],
                    "priority": round(priority, 3),
                    "reason": f"Appears in {item['count']} target job descriptions but is not explicit in the resume.",
                }
            )
    return sorted(gaps, key=lambda x: x["priority"], reverse=True)

