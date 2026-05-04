from agents import career_strategy_agent as strategy_module
from agents import info_parser_agent as info_module
from agents import project_agent as project_module
from core import supervisor as supervisor_module
from tools.llm_tool import LLMResult
from tools.resume_tool import compute_skill_gaps, compute_skill_priorities
from tools.skill_normalizer import canonicalize_skill, canonicalize_skill_list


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
        "subscores": {
            "skill_gap_coverage": 5,
            "resume_differentiation": 7,
            "modification_potential": 6,
            "feasibility": 8,
            "interview_defensibility": 6.7,
            "repo_quality": 5,
        },
        "course_like_risk": {"is_course_like": False, "signals": [], "risk_level": "low"},
    }


def _info_parser_payload():
    return {
        "user_profile": {
            "skills": [
                {
                    "name": "LangGraph",
                    "category": "agent_framework",
                    "evidence": ["Implemented a LangGraph supervisor workflow."],
                    "proficiency_signal": "project_used",
                    "source_project": "Career Agent",
                },
                {
                    "name": "Qwen",
                    "category": "llm",
                    "evidence": ["Used DashScope-compatible Qwen JSON calls."],
                    "proficiency_signal": "project_used",
                    "source_project": "Career Agent",
                },
            ],
            "projects": [
                {
                    "name": "智能职业项目评估系统",
                    "description": "基于 LangGraph 的多智能体系统，用于评估 GitHub 项目是否适合 AI Agent 实习岗位。",
                    "role": "独立开发者",
                    "problem": "候选人难以判断开源项目是否能补足岗位技能缺口。",
                    "technical_stack": ["LangGraph", "Qwen", "SQLite", "Streamlit"],
                    "agent_patterns": ["supervisor", "reflection", "bounded_react"],
                    "responsibilities": ["设计状态图", "实现项目评分", "生成职业策略"],
                    "achievements": ["完成 LLM-powered supervisor"],
                    "metrics": [],
                    "difficulty": ["结构化 JSON 校验", "搜索质量反思"],
                    "skills_demonstrated": ["LangGraph", "Qwen", "SQLite"],
                    "maturity": "portfolio",
                    "resume_value": "strong",
                }
            ],
            "profile_summary": "AI Agent project builder.",
            "experience_signals": {"has_agent_project": True},
            "parse_quality": {"confidence": 0.9},
            "raw_length": 0,
        },
        "jd_requirements": {
            "total_jds": 1,
            "required_skills": [
                {
                    "skill": "LangGraph",
                    "category": "agent_framework",
                    "frequency": 1.0,
                    "importance": "core",
                    "evidence": ["Role asks for LangGraph."],
                    "role_relevance": "Required for agent workflow orchestration.",
                    "count": 1,
                },
                {
                    "skill": "RAG",
                    "category": "retrieval",
                    "frequency": 1.0,
                    "importance": "core",
                    "evidence": ["Role asks for RAG."],
                    "role_relevance": "Required for retrieval systems.",
                    "count": 1,
                },
            ],
            "responsibility_patterns": ["Build agent workflows"],
            "preferred_project_signals": ["Evaluation-driven agent project"],
            "top_skills": ["LangGraph", "RAG"],
        },
    }


def test_info_parser_llm_structured_success(monkeypatch):
    monkeypatch.setattr(
        info_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=True, data=_info_parser_payload()),
    )
    state = _state()
    state["resume_text"] = "智能职业项目评估系统：基于 LangGraph 的多智能体系统。"

    result = info_module.info_parser_agent(state)

    assert result["quality_flags"]["resume_parser_mode"] == "llm_only"
    assert result["quality_flags"]["resume_parser_fallback_used"] is False
    assert result["user_profile"]["projects"][0]["name"] == "智能职业项目评估系统"
    assert result["user_profile"]["projects"][0]["agent_patterns"] == ["supervisor", "reflection", "bounded_react"]
    assert result["skill_priorities"][0]["skill"] == "RAG"
    assert result["skill_priorities"][0]["priority_type"] == "missing"
    assert result["skill_gaps"][0]["skill"] == "RAG"


def test_info_parser_payload_includes_pdf_metadata(monkeypatch):
    captured = {}

    def fake_qwen(task, system_prompt, payload, **kwargs):
        captured["payload"] = payload
        return LLMResult(ok=True, data=_info_parser_payload())

    monkeypatch.setattr(info_module, "call_qwen_json", fake_qwen)
    state = _state()
    state["resume_input_metadata"] = {
        "input_type": "pdf",
        "page_count": 2,
        "char_count": 1200,
        "empty_pages": 1,
        "extraction_warning": "1 PDF page(s) had no extractable text.",
    }

    result = info_module.info_parser_agent(state)

    assert result["quality_flags"]["info_parsed"] is True
    assert captured["payload"]["resume_input_metadata"]["input_type"] == "pdf"
    assert any("layout artifacts" in note for note in captured["payload"]["extraction_notes"])
    assert any("1 PDF page" in note for note in captured["payload"]["extraction_notes"])


def test_info_parser_llm_failure_does_not_keyword_fallback(monkeypatch):
    monkeypatch.setattr(
        info_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=False, error="Qwen disabled or DASHSCOPE_API_KEY is not set."),
    )
    state = _state()
    state["resume_text"] = "Python LangGraph RAG project"

    result = info_module.info_parser_agent(state)

    assert result["user_profile"] == {}
    assert result["jd_requirements"] == {}
    assert result["skill_priorities"] == []
    assert result["skill_gaps"] == []
    assert result["quality_flags"]["info_parsed"] is False
    assert result["quality_flags"]["resume_parser_fallback_used"] is False
    assert "DASHSCOPE_API_KEY" in result["quality_flags"]["info_parse_error"]


def test_compute_skill_gaps_handles_structured_skill_objects():
    gaps = compute_skill_gaps(
        {"skills": [{"name": "LangGraph"}, {"name": "Qwen"}]},
        {
            "required_skills": [
                {"skill": "LangGraph", "frequency": 1.0, "importance": "core", "category": "agent"},
                {"skill": "RAG", "frequency": 0.8, "importance": "core", "category": "retrieval"},
            ]
        },
    )

    assert len(gaps) == 1
    assert gaps[0]["skill"] == "RAG"
    assert gaps[0]["category"] == "retrieval"


def test_compute_skill_priorities_ranks_frequency_and_resume_strength():
    priorities = compute_skill_priorities(
        {
            "skills": [
                {"name": "RAG", "evidence": ["Listed in skills"]},
                {"name": "LangGraph", "evidence": ["Built with LangGraph"], "source_project": "Agent Platform"},
            ],
            "projects": [
                {
                    "name": "Agent Platform",
                    "technical_stack": ["LangGraph"],
                    "responsibilities": ["Designed graph workflow"],
                    "achievements": ["Shipped supervisor"],
                    "difficulty": ["State management"],
                },
                {"name": "RAG Demo", "technical_stack": ["RAG"]},
            ],
        },
        {
            "required_skills": [
                {"skill": "Docker", "frequency": 1.0, "importance": "core", "category": "infra"},
                {"skill": "RAG", "frequency": 1.0, "importance": "core", "category": "retrieval"},
                {"skill": "SQL", "frequency": 0.3, "importance": "supporting", "category": "data"},
                {"skill": "LangGraph", "frequency": 1.0, "importance": "core", "category": "agent"},
            ]
        },
    )

    by_skill = {item["skill"]: item for item in priorities}
    assert by_skill["Docker"]["resume_status"] == "missing"
    assert by_skill["Docker"]["priority_type"] == "missing"
    assert by_skill["RAG"]["resume_status"] == "present_weak"
    assert by_skill["RAG"]["priority_type"] == "needs_depth"
    assert by_skill["LangGraph"]["resume_status"] == "present_strong"
    assert by_skill["LangGraph"]["priority_type"] == "maintain_strength"
    assert by_skill["Docker"]["priority_score"] > by_skill["RAG"]["priority_score"] > by_skill["SQL"]["priority_score"]


def test_skill_normalizer_canonicalizes_rag_aliases():
    skills = canonicalize_skill_list(["RAG", "Retrieval-Augmented Generation", "检索增强生成"])

    assert len(skills) == 1
    assert skills[0]["canonical_skill"] == "RAG"
    assert '"retrieval augmented generation"' in skills[0]["query_terms"]


def test_compute_skill_priorities_merges_jd_aliases():
    priorities = compute_skill_priorities(
        {"skills": [], "projects": []},
        {
            "required_skills": [
                {"skill": "RAG", "frequency": 0.6, "importance": "supporting", "evidence": ["RAG required"]},
                {
                    "skill": "Retrieval-Augmented Generation",
                    "frequency": 0.5,
                    "importance": "core",
                    "evidence": ["Retrieval required"],
                },
            ]
        },
    )

    rag_items = [item for item in priorities if item["canonical_skill"] == "RAG"]
    assert len(rag_items) == 1
    assert rag_items[0]["jd_frequency"] == 1.0
    assert rag_items[0]["jd_importance"] == "core"
    assert rag_items[0]["priority_type"] == "missing"


def test_compute_skill_priorities_matches_chinese_resume_alias_to_english_jd():
    priorities = compute_skill_priorities(
        {
            "skills": [],
            "projects": [
                {
                    "name": "Knowledge Assistant",
                    "technical_stack": ["检索增强生成"],
                    "responsibilities": ["Built retrieval workflow"],
                    "achievements": ["Answered domain questions"],
                }
            ],
        },
        {"required_skills": [{"skill": "RAG", "frequency": 1.0, "importance": "core", "category": "retrieval"}]},
    )

    assert priorities[0]["canonical_skill"] == "RAG"
    assert priorities[0]["resume_status"] == "present_strong"
    assert priorities[0]["priority_type"] == "maintain_strength"
    assert compute_skill_gaps({"projects": [{"technical_stack": ["检索增强生成"]}]}, {"required_skills": [{"skill": "RAG", "frequency": 1.0}]}) == []


def test_unknown_skill_survives_priority_and_query_generation():
    priorities = compute_skill_priorities(
        {"skills": [], "projects": []},
        {"required_skills": [{"skill": "GraphRerankerX", "frequency": 0.8, "importance": "core"}]},
    )

    assert priorities[0]["skill"] == "GraphRerankerX"
    assert priorities[0]["canonical_skill"] == "GraphRerankerX"
    assert priorities[0]["query_terms"] == ["GraphRerankerX"]
    queries = project_module.generate_github_queries(priorities, "AI Agent Intern")
    assert "GraphRerankerX" in " ".join(queries)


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


def test_llm_supervisor_valid_action_directly_routes(monkeypatch):
    def fake_qwen(*args, **kwargs):
        return LLMResult(
            ok=True,
            data={
                "next_action": "FINAL_REPORT",
                "reason": "Enough information for a conservative report.",
                "confidence": 0.9,
                "risk_flags": ["manual_stop"],
                "agent_instructions": {},
                "expected_state_change": "Assemble final report.",
            },
        )

    state = _state()
    monkeypatch.setattr(supervisor_module, "call_qwen_json", fake_qwen)

    result = supervisor_module.supervisor_node(state)

    assert result["next_action"] == "FINAL_REPORT"
    trace = result["quality_flags"]["supervisor_decision_trace"][-1]
    assert trace["source"] == "llm"
    assert trace["llm_action"] == "FINAL_REPORT"
    assert trace["decision_failure_reason"] is None


def test_llm_supervisor_invalid_action_fails_closed(monkeypatch):
    monkeypatch.setattr(
        supervisor_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(
            ok=True,
            data={
                "next_action": "INVENT_TOOL",
                "reason": "Bad action.",
                "confidence": 0.95,
                "risk_flags": [],
                "agent_instructions": {},
                "expected_state_change": "Invalid.",
            },
        ),
    )

    result = supervisor_module.supervisor_node(_state())

    assert result["next_action"] == "FINAL_REPORT"
    assert result["quality_flags"]["supervisor_decision_failed"] is True
    assert "Invalid supervisor action" in result["quality_flags"]["supervisor_decision_trace"][-1]["decision_failure_reason"]


def test_llm_supervisor_low_confidence_fails_closed(monkeypatch):
    monkeypatch.setattr(
        supervisor_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(
            ok=True,
            data={
                "next_action": "FINAL_REPORT",
                "reason": "Unsure.",
                "confidence": 0.4,
                "risk_flags": [],
                "agent_instructions": {},
                "expected_state_change": "Maybe stop.",
            },
        ),
    )

    result = supervisor_module.supervisor_node(_state())

    assert result["next_action"] == "FINAL_REPORT"
    assert "confidence below threshold" in result["quality_flags"]["supervisor_decision_trace"][-1]["decision_failure_reason"]


def test_llm_supervisor_guardrail_blocks_memory_before_strategy(monkeypatch):
    monkeypatch.setattr(
        supervisor_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(
            ok=True,
            data={
                "next_action": "UPDATE_MEMORY",
                "reason": "Premature persistence.",
                "confidence": 0.9,
                "risk_flags": [],
                "agent_instructions": {},
                "expected_state_change": "Save memory.",
            },
        ),
    )

    result = supervisor_module.supervisor_node(_state())

    assert result["next_action"] == "FINAL_REPORT"
    assert "before career_strategy" in result["quality_flags"]["supervisor_decision_trace"][-1]["decision_failure_reason"]


def test_project_search_supervisor_signal_usable_with_risks(monkeypatch):
    def fake_search(queries, per_query, include_readme):
        return [_project("candidate", score=7.0)]

    def fake_reflect(evaluated, memory):
        return {
            "is_low_quality": True,
            "quality_score": 5.8,
            "flags": ["mostly_course_assignments"],
            "summary": "risky but usable",
        }

    risky = _project("candidate", score=6.4)
    risky["course_like_risk"] = {"is_course_like": True, "signals": ["course"], "risk_level": "medium"}
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: risky)
    monkeypatch.setattr(project_module, "reflect_search_quality", fake_reflect)
    monkeypatch.setattr(project_module, "call_qwen_json", lambda *args, **kwargs: LLMResult(ok=False, error="unused"))

    result = project_module.project_agent(_state())
    signal = result["quality_flags"]["project_search_supervisor_signal"]

    assert signal["quality_level"] == "usable_with_risks"
    assert signal["minimum_viable_project_found"] is True
    assert signal["recoverable_issues"] == ["mostly_course_assignments"]


def test_project_comparison_high_duplicate_lowers_differentiation(monkeypatch):
    def fake_search(queries, per_query, include_readme):
        return [_project("candidate", score=7.0)]

    def fake_qwen(task, *args, **kwargs):
        if task == "resume_project_comparison":
            return LLMResult(
                ok=True,
                data={
                    "status": "completed",
                    "most_similar_resume_project": "Career Agent",
                    "overlap_skills": ["LangGraph"],
                    "new_skill_value": [],
                    "duplicate_risk": "high",
                    "differentiation_opportunities": [],
                    "upgrade_existing_project_fit": "high",
                    "fork_new_project_fit": "low",
                    "comparison_reason": "The GitHub project duplicates the existing agent workflow project.",
                },
            )
        return LLMResult(ok=False, error="unused")

    state = _state()
    state["user_profile"] = {
        "projects": [
            {
                "name": "Career Agent",
                "description": "LangGraph agent workflow evaluator",
                "technical_stack": ["LangGraph"],
                "skills_demonstrated": ["LangGraph"],
            }
        ]
    }
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=7.0))
    monkeypatch.setattr(
        project_module,
        "reflect_search_quality",
        lambda evaluated, memory: {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"},
    )
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(state)
    project = result["evaluated_projects"][0]

    assert project["resume_project_comparison"]["duplicate_risk"] == "high"
    assert project["duplicate_resume_risk"] is True
    assert project["subscores"]["resume_differentiation"] < 7.0


def test_project_comparison_new_skill_value_boosts_project(monkeypatch):
    def fake_search(queries, per_query, include_readme):
        return [_project("candidate", score=7.0)]

    def fake_qwen(task, *args, **kwargs):
        if task == "resume_project_comparison":
            return LLMResult(
                ok=True,
                data={
                    "status": "completed",
                    "most_similar_resume_project": "Career Agent",
                    "overlap_skills": ["LangGraph"],
                    "new_skill_value": ["evaluation", "deployment"],
                    "duplicate_risk": "low",
                    "differentiation_opportunities": ["Add benchmark evaluation", "Add deployment workflow"],
                    "upgrade_existing_project_fit": "medium",
                    "fork_new_project_fit": "high",
                    "comparison_reason": "Adds evaluation and deployment capabilities missing from the resume project.",
                },
            )
        return LLMResult(ok=False, error="unused")

    state = _state()
    state["user_profile"] = {
        "projects": [{"name": "Career Agent", "description": "LangGraph agent workflow evaluator"}]
    }
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=7.0))
    monkeypatch.setattr(
        project_module,
        "reflect_search_quality",
        lambda evaluated, memory: {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"},
    )
    monkeypatch.setattr(project_module, "call_qwen_json", fake_qwen)

    result = project_module.project_agent(state)
    project = result["evaluated_projects"][0]

    assert project["resume_project_comparison"]["new_skill_value"] == ["evaluation", "deployment"]
    assert "Add benchmark evaluation" in project["resume_project_comparison"]["differentiation_opportunities"]
    assert project["subscores"]["modification_potential"] > 6.0


def test_project_comparison_failure_marks_project_and_signal(monkeypatch):
    def fake_search(queries, per_query, include_readme):
        return [_project("candidate", score=7.0)]

    state = _state()
    state["user_profile"] = {"projects": [{"name": "Career Agent", "description": "Agent workflow"}]}
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=7.0))
    monkeypatch.setattr(
        project_module,
        "reflect_search_quality",
        lambda evaluated, memory: {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"},
    )
    monkeypatch.setattr(
        project_module,
        "call_qwen_json",
        lambda *args, **kwargs: LLMResult(ok=False, error="comparison timeout"),
    )

    result = project_module.project_agent(state)

    assert result["evaluated_projects"][0]["resume_project_comparison"]["status"] == "failed"
    assert "resume_project_comparison_failed" in result["quality_flags"]["project_search_supervisor_signal"]["recoverable_issues"]


def test_project_agent_uses_supervisor_query_instruction():
    queries = project_module.generate_github_queries(
        [{"skill": "rag"}],
        "AI Agent Intern",
        instruction={
            "focus_skills": ["evaluation", "langgraph"],
            "avoid_patterns": ["tutorial"],
            "search_strategy": "recent portfolio",
        },
    )

    joined = " ".join(queries).lower()
    assert "evaluation" in joined
    assert "langgraph" in joined
    assert "recent portfolio" in joined
    assert "-tutorial" in joined


def test_project_agent_query_generation_uses_canonical_terms_and_filters_chinese():
    queries = project_module.generate_github_queries(
        [
            {
                "skill": "RAG",
                "canonical_skill": "RAG",
                "query_terms": ["RAG", '"retrieval augmented generation"', "检索增强生成"],
                "priority_score": 1.0,
                "priority_type": "needs_depth",
                "resume_status": "present_weak",
            },
            {
                "skill": "LangGraph",
                "canonical_skill": "LangGraph",
                "query_terms": ["LangGraph"],
                "priority_score": 0.8,
                "priority_type": "maintain_strength",
                "resume_status": "present_strong",
            },
        ],
        "AI Agent Intern",
        instruction={"focus_skills": ["检索增强生成"], "avoid_patterns": ["tutorial AND course"]},
    )

    joined = " ".join(queries)
    assert "RAG" in joined
    assert "检索增强生成" not in joined
    assert "-tutorial course" in joined
    assert " AND " not in f" {joined} "


def test_project_agent_queries_prefer_skill_priorities(monkeypatch):
    calls = {"queries": []}

    def fake_search(queries, per_query, include_readme):
        calls["queries"].append(queries)
        return [_project("candidate")]

    state = _state()
    state["skill_gaps"] = [{"skill": "docker"}]
    state["skill_priorities"] = [
        {"skill": "RAG", "priority_score": 0.9, "priority_type": "needs_depth"},
        {"skill": "LangGraph", "priority_score": 0.7, "priority_type": "maintain_strength"},
    ]
    monkeypatch.setattr(project_module, "search_projects", fake_search)
    monkeypatch.setattr(project_module, "evaluate_project", lambda project, *_: _project(project["name"], score=8.0))
    monkeypatch.setattr(
        project_module,
        "reflect_search_quality",
        lambda evaluated, memory: {"is_low_quality": False, "quality_score": 8, "flags": [], "summary": "good"},
    )
    monkeypatch.setattr(project_module, "call_qwen_json", lambda *args, **kwargs: LLMResult(ok=False, error="unused"))

    project_module.project_agent(state)

    sent = " ".join(query for queries in calls["queries"] for query in queries).lower()
    assert "rag" in sent
    assert "langgraph" in sent
    assert "docker" not in sent


def test_career_strategy_context_includes_supervisor_instruction():
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]
    state["skill_priorities"] = [{"skill": "RAG", "priority_type": "needs_depth", "priority_score": 0.9}]
    state["agent_instructions"] = {
        "career_strategy": {
            "strategy_mode": "use_best_available_with_risk_disclosure",
            "must_address_risks": ["mostly_course_assignments"],
            "preferred_decision": "fork_and_modify_new_github_project",
            "completion_standard_focus": ["manual validation"],
        }
    }

    context = strategy_module.build_compact_strategy_context(state)

    instruction = context["supervisor_strategy_instruction"]
    assert context["skill_priorities"][0]["skill"] == "RAG"
    assert context["skill_priorities"][0]["priority_type"] == "needs_depth"
    assert instruction["strategy_mode"] == "use_best_available_with_risk_disclosure"
    assert instruction["must_address_risks"] == ["mostly_course_assignments"]
    assert instruction["completion_standard_focus"] == ["manual validation"]


def test_deterministic_strategy_respects_supervisor_instruction():
    state = _state()
    state["evaluated_projects"] = [_project("candidate", score=8.0)]
    state["agent_instructions"] = {
        "career_strategy": {
            "strategy_mode": "use_best_available_with_risk_disclosure",
            "must_address_risks": ["mostly_course_assignments"],
            "preferred_decision": "upgrade_existing_project",
            "completion_standard_focus": ["manual validation"],
        }
    }

    strategy = strategy_module.build_deterministic_strategy(state)

    assert strategy["decision"] == "upgrade_existing_project"
    assert "Supervisor strategy mode" in strategy["rationale"]
    assert any("mostly_course_assignments" in risk for risk in strategy["risks"])
    assert any("manual validation" in item for item in strategy["completion_standard"])
