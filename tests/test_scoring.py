from tools.scoring_tool import evaluate_project, reflect_search_quality


def test_evaluate_project_scores_and_detects_coverage():
    project = {
        "name": "langgraph-rag-agent",
        "description": "LangGraph RAG agent with SQLite memory",
        "readme": "This project implements LangGraph, RAG, evaluation, and SQLite memory.",
        "topics": ["langgraph", "rag"],
        "stargazers_count": 120,
        "forks_count": 20,
        "updated_at": "2026-01-01T00:00:00Z",
        "html_url": "https://github.com/example/langgraph-rag-agent",
        "has_readme": True,
    }
    skill_gaps = [{"skill": "langgraph"}, {"skill": "sqlite"}, {"skill": "docker"}]
    result = evaluate_project(project, skill_gaps, {"projects": []}, {})
    assert result["final_score"] > 0
    assert "langgraph" in result["covered_skill_gaps"]
    assert result["subscores"]["skill_gap_coverage"] > 0


def test_reflect_search_quality_flags_empty_results():
    reflection = reflect_search_quality([])
    assert reflection["is_low_quality"] is True
    assert "no_projects_found" in reflection["flags"]

