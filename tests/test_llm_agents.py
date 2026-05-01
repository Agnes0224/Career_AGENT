from agents import career_strategy_agent as strategy_module
from agents import project_agent as project_module
from core.supervisor import decide_next_action
from tools.llm_tool import LLMResult


def _state():
    return {
        "resume_text": "Built a Python chatbot.",
        "jd_texts": ["AI agent internship with LangGraph and RAG."],
        "target_role": "AI Agent Intern",
        "memory_context": {},
        "user_profile": {"projects": []},
        "jd_requirements": {"required_skills": ["langgraph", "rag"]},
        "skill_gaps": [{"skill": "langgraph"}, {"skill": "rag"}],
        "quality_flags": {},
        "retry_count": {},
        "messages": [],
    }


def _project(name="repo", score=7.0):
    return {
        "name": name,
        "full_name": f"example/{name}",
        "html_url": f"https://github.com/example/{name}",
        "readme": "LangGraph RAG agent",
        "stargazers_count": 10,
        "forks_count": 1,
        "final_score": score,
        "covered_skill_gaps": ["langgraph"],
        "subscores": {"skill_gap_coverage": 5},
        "course_like_risk": {"is_course_like": False, "signals": [], "risk_level": "low"},
    }


def test_project_agent_refines_queries_after_low_quality(monkeypatch):
    calls = {"search": [], "reflect": 0}

    def fake_search(queries, per_query, include_readme):
        calls["search"].append(queries)
        return [_project("candidate")]

    def fake_evaluate(project, skill_gaps, user_profile, memory):
        return _project(project["name"], score=6.0)

    def fake_reflect(evaluated, memory):
        calls["reflect"] += 1
        if calls["reflect"] == 1:
            return {"is_low_quality": True, "quality_score": 2, "flags": ["weak"], "summary": "weak"}
        return {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"}

    def fake_qwen(*args, **kwargs):
        return LLMResult(
            ok=True,
            data={
                "action": "refine_queries",
                "queries": ["refined langgraph rag portfolio in:readme language:Python"],
            },
        )

    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", fake_evaluate)
    monkeypatch.setattr(project_module, "reflect_search_quality", fake_reflect)
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(_state())

    assert len(calls["search"]) == 2
    assert result["github_queries"] == ["refined langgraph rag portfolio in:readme language:Python"]
    assert result["quality_flags"]["project_search"]["is_low_quality"] is False
    assert any(step["action"] == "refine_queries" for step in result["quality_flags"]["project_react_trace"])


def test_project_agent_sanitizes_generated_and_refined_queries(monkeypatch):
    calls = {"search": [], "reflect": 0}

    def fake_search(queries, per_query, include_readme):
        calls["search"].append(queries)
        return [_project("candidate")]

    def fake_reflect(evaluated, memory):
        calls["reflect"] += 1
        if calls["reflect"] == 1:
            return {"is_low_quality": True, "quality_score": 2, "flags": ["weak"], "summary": "weak"}
        return {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"}

    def fake_qwen(*args, **kwargs):
        return LLMResult(
            ok=True,
            data={
                "action": "refine_queries",
                "queries": ["LangGraph AND RAG OR agent NOT course in:readme language:Python"],
            },
        )

    state = _state()
    state["target_role"] = "AI Agent Intern AND LangGraph OR RAG NOT course"
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=6.0))
    monkeypatch.setattr(project_module, "reflect_search_quality", fake_reflect)
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(state)

    sent_queries = [query for round_queries in calls["search"] for query in round_queries]
    assert all(" AND " not in f" {query} " for query in sent_queries)
    assert all(" OR " not in f" {query} " for query in sent_queries)
    assert all(" NOT " not in f" {query} " for query in sent_queries)
    assert result["github_queries"] == ["LangGraph RAG agent course in:readme language:Python"]


def test_project_agent_stops_when_search_quality_is_acceptable(monkeypatch):
    calls = {"search": 0, "qwen": 0}

    def fake_search(queries, per_query, include_readme):
        calls["search"] += 1
        return [_project("candidate")]

    def fake_qwen(*args, **kwargs):
        calls["qwen"] += 1
        return LLMResult(ok=True, data={"action": "refine_queries", "queries": ["unused"]})

    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=8.0))
    monkeypatch.setattr(
        project_module,
        "reflect_search_quality",
        lambda evaluated, memory: {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"},
    )
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(_state())

    assert calls["search"] == 1
    assert calls["qwen"] == 0
    assert result["quality_flags"]["project_agent_exhausted"] is True


def test_project_agent_rejects_invalid_qwen_action_and_preserves_scores(monkeypatch):
    def fake_search(queries, per_query, include_readme):
        return [_project("candidate")]

    def fake_reflect(evaluated, memory):
        return {"is_low_quality": True, "quality_score": 1, "flags": ["weak"], "summary": "weak"}

    def fake_qwen(*args, **kwargs):
        return LLMResult(ok=True, data={"action": "arbitrary_tool", "final_score": 10, "queries": ["bad"]})

    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=4.2))
    monkeypatch.setattr(project_module, "reflect_search_quality", fake_reflect)
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(_state())

    assert result["evaluated_projects"][0]["final_score"] == 4.2
    assert any(
        step["action"] == "refine_queries" and step["observation"].get("invalid_action") == "arbitrary_tool"
        for step in result["quality_flags"]["project_react_trace"]
    )


def _strategy_payload(decision="fork_and_modify_new_github_project"):
    return {
        "decision": decision,
        "selected_project": "example/candidate",
        "rationale": "Strong role match",
        "roadmap_1_2_weeks": [{"days": "1-2", "goal": "Run it", "tasks": ["Install"]}],
        "completion_standard": ["Runs locally"],
        "resume_bullets": ["Improved an agent project."],
        "interview_followups": [{"question": "Why?", "expected_answer_points": ["Fit"]}],
        "risks": ["Validate manually"],
    }


def test_career_strategy_draft_critique_revise_flow(monkeypatch):
    responses = [
        LLMResult(ok=True, data=_strategy_payload()),
        LLMResult(ok=True, data={"needs_revision": True, "quality_score": 6, "summary": "needs work"}),
        LLMResult(ok=True, data={**_strategy_payload(), "resume_bullets": ["Revised bullet."]}),
        LLMResult(ok=True, data={"needs_revision": False, "quality_score": 9, "summary": "complete"}),
    ]

    monkeypatch.setattr(strategy_module, "call_qwen_json", lambda *args, **kwargs: responses.pop(0))
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    assert result["career_strategy"]["resume_bullets"] == ["Revised bullet."]
    assert result["quality_flags"]["strategy_quality"]["revision_performed"] is True
    assert result["quality_flags"]["strategy_quality"]["score"] == 9


def test_career_strategy_requests_json_schema_for_strategy_outputs(monkeypatch):
    responses = [
        LLMResult(ok=True, data=_strategy_payload(), response_format="json_schema"),
        LLMResult(ok=True, data={"needs_revision": True, "quality_score": 6, "summary": "needs work"}),
        LLMResult(ok=True, data={**_strategy_payload(), "resume_bullets": ["Revised bullet."]}, response_format="json_schema"),
        LLMResult(ok=True, data={"needs_revision": False, "quality_score": 9, "summary": "complete"}),
    ]
    calls = []

    def fake_qwen(task, system_prompt, payload, **kwargs):
        calls.append((task, kwargs))
        return responses.pop(0)

    monkeypatch.setattr(strategy_module, "call_qwen_json", fake_qwen)
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    strategy_module.career_strategy_agent(state)

    strategy_calls = [kwargs for task, kwargs in calls if task in {"career_strategy_draft", "career_strategy_revise"}]
    assert len(strategy_calls) == 2
    assert all(call["response_format"]["type"] == "json_schema" for call in strategy_calls)


def test_career_strategy_falls_back_on_invalid_qwen_json(monkeypatch):
    monkeypatch.setattr(
        strategy_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=False, error="Qwen returned invalid JSON."),
    )
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    assert result["quality_flags"]["strategy_quality"]["fallback_used"] is True
    assert result["career_strategy"]["decision"] == "fork_and_modify_new_github_project"


def test_career_strategy_keeps_qwen_draft_when_revision_times_out(monkeypatch):
    draft = {**_strategy_payload(), "resume_bullets": ["Qwen draft bullet."]}
    responses = [
        LLMResult(ok=True, data=draft),
        LLMResult(
            ok=True,
            data={
                "needs_revision": True,
                "quality_score": 6,
                "summary": "usable but could improve",
                "revision_instructions": "Tighten resume bullets.",
            },
        ),
        LLMResult(ok=False, error="Qwen call failed: timeout"),
    ]
    payloads = []

    def fake_qwen(task, system_prompt, payload, **kwargs):
        payloads.append((task, payload, kwargs))
        return responses.pop(0)

    monkeypatch.setattr(strategy_module, "call_qwen_json", fake_qwen)
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    quality = result["quality_flags"]["strategy_quality"]
    assert result["career_strategy"]["resume_bullets"] == ["Qwen draft bullet."]
    assert quality["fallback_used"] is False
    assert quality["partial_qwen_used"] is True
    assert "timeout" in quality["degraded_reason"]
    revise_payload = payloads[2][1]
    assert "compact_context" not in revise_payload
    assert len(revise_payload["selected_project_evidence"]) == 1


def test_career_strategy_rejects_wrong_schema_and_falls_back(monkeypatch):
    draft = {
        **_strategy_payload(),
        "roadmap_1_2_weeks": ["Run the project", {"days": "3-5", "goal": "Improve", "tasks": "Add evals"}],
        "interview_followups": ["Why did you choose this project?"],
        "completion_standard": "Public GitHub repo with demo",
    }
    responses = [
        LLMResult(ok=True, data=draft),
        LLMResult(ok=True, data={"needs_revision": False, "quality_score": 8, "summary": "good"}),
    ]
    monkeypatch.setattr(strategy_module, "call_qwen_json", lambda *args, **kwargs: responses.pop(0))
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    strategy = result["career_strategy"]
    assert result["quality_flags"]["strategy_quality"]["fallback_used"] is True
    assert "schema validation failed" in result["quality_flags"]["strategy_quality"]["fallback_reason"]
    assert all(isinstance(item, dict) for item in strategy["interview_followups"])
    assert all(isinstance(item, dict) for item in strategy["roadmap_1_2_weeks"])


def test_career_strategy_returns_stable_streamlit_schema(monkeypatch):
    responses = [
        LLMResult(ok=True, data=_strategy_payload()),
        LLMResult(ok=True, data={"needs_revision": False, "quality_score": 8, "summary": "good"}),
    ]
    monkeypatch.setattr(strategy_module, "call_qwen_json", lambda *args, **kwargs: responses.pop(0))
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)
    strategy = result["career_strategy"]

    assert set(strategy) == {
        "decision",
        "selected_project",
        "rationale",
        "roadmap_1_2_weeks",
        "resume_bullets",
        "interview_followups",
        "completion_standard",
        "risks",
    }
    assert isinstance(strategy["selected_project"], str)
    assert isinstance(strategy["rationale"], str)
    assert all(isinstance(item, dict) for item in strategy["roadmap_1_2_weeks"])
    assert all(isinstance(item, str) for item in strategy["resume_bullets"])
    assert all(isinstance(item, dict) for item in strategy["interview_followups"])
    assert all(isinstance(item, str) for item in strategy["completion_standard"])
    assert all(isinstance(item, str) for item in strategy["risks"])


def _contains_key(value, key):
    if isinstance(value, dict):
        return key in value or any(_contains_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False


def test_compact_strategy_context_excludes_readme_and_limits_projects():
    state = _state()
    state["evaluated_projects"] = [
        {**_project(f"candidate-{index}", score=8.0 - index), "readme": "README SHOULD NOT PASS TO QWEN"}
        for index in range(8)
    ]

    context = strategy_module.build_compact_strategy_context(state)

    assert len(context["project_evidence_summary"]) == 5
    assert not _contains_key(context, "readme")
    assert "README SHOULD NOT PASS TO QWEN" not in str(context)


def test_compact_strategy_context_truncates_long_descriptions():
    state = _state()
    state["evaluated_projects"] = [
        {**_project("candidate", score=8.0), "description": "x" * 1000}
    ]

    context = strategy_module.build_compact_strategy_context(state)

    description = context["project_evidence_summary"][0]["description"]
    assert len(description) <= 300
    assert description.endswith("...")


def test_oversized_strategy_context_triggers_truncation(monkeypatch):
    captured_payloads = []

    def fake_qwen(task, system_prompt, payload, **kwargs):
        captured_payloads.append(payload)
        return LLMResult(ok=False, error="Qwen returned invalid JSON.")

    monkeypatch.setattr(strategy_module, "call_qwen_json", fake_qwen)
    monkeypatch.setattr(strategy_module, "MAX_STRATEGY_CONTEXT_CHARS", 900)
    state = _state()
    state["skill_gaps"] = [
        {"skill": f"skill-{index}", "reason": "long reason " * 200, "priority": index}
        for index in range(10)
    ]
    state["evaluated_projects"] = [
        {**_project(f"candidate-{index}", score=8.0 - index), "description": "long description " * 100}
        for index in range(6)
    ]

    result = strategy_module.career_strategy_agent(state)

    assert result["quality_flags"]["strategy_context_truncated"] is True
    assert result["quality_flags"]["strategy_projects_passed_to_llm"] == 3
    assert result["quality_flags"]["strategy_context_size"] <= strategy_module.MAX_STRATEGY_CONTEXT_CHARS or captured_payloads


def test_qwen_timeout_fallback_records_fallback_reason(monkeypatch):
    monkeypatch.setattr(
        strategy_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=False, error="Qwen call failed: timeout"),
    )
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    quality = result["quality_flags"]["strategy_quality"]
    assert quality["fallback_used"] is True
    assert "timeout" in quality["fallback_reason"]


def test_deterministic_strategy_fallback_without_dashscope_key(monkeypatch):
    monkeypatch.setattr(
        strategy_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=False, error="Qwen disabled or DASHSCOPE_API_KEY is not set."),
    )
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]

    result = strategy_module.career_strategy_agent(state)

    assert result["quality_flags"]["strategy_quality"]["fallback_used"] is True
    assert "DASHSCOPE_API_KEY" in result["quality_flags"]["strategy_quality"]["fallback_reason"]
    assert result["career_strategy"]["resume_bullets"]


def test_supervisor_does_not_repeat_project_agent_after_internal_exhaustion():
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=4.0)]
    state["quality_flags"] = {
        "project_agent_exhausted": True,
        "project_search": {"is_low_quality": True},
    }

    assert decide_next_action(state) == "GENERATE_CAREER_STRATEGY"
