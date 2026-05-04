"""Streamlit dashboard for the Career Agent."""

from __future__ import annotations

import json

import streamlit as st

from core.config import DATA_DIR, QWEN_MODEL
from core.graph import run_career_agent
from tools.resume_file_tool import extract_resume_file, manual_resume_metadata


st.set_page_config(page_title="Career Agent", layout="wide")
st.title("Career Agent")
st.caption("LangGraph multi-agent project value evaluation and skill-gap strategy system")


def _load_sample_resume() -> str:
    return (DATA_DIR / "sample_resume.txt").read_text(encoding="utf-8")


def _load_sample_jobs() -> str:
    rows = []
    with (DATA_DIR / "sample_jobs.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line)["text"])
    return "\n\n---JD---\n\n".join(rows)


def _as_list(value) -> list:
    if not value:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _project_name(project: dict) -> str:
    return project.get("full_name") or project.get("name") or "Unnamed project"


def _project_url(project: dict) -> str | None:
    return project.get("html_url") or project.get("url")


def _score(project: dict, key: str):
    if key == "final_score":
        return project.get("final_score")
    return project.get("subscores", {}).get(key, project.get(key))


def _signals_text(items: list) -> str:
    return ", ".join(str(item) for item in items) if items else "None detected"


def _trace_round(value) -> str:
    return "" if value is None else str(value)


def _show_project_link(project: dict) -> None:
    url = _project_url(project)
    if url:
        st.markdown(f"[{_project_name(project)}]({url})")
    else:
        st.write(_project_name(project))


def _render_career_strategy(strategy: dict) -> None:
    st.subheader("Career strategy")
    if not strategy:
        st.warning("No career strategy was produced.")
        return

    selected = strategy.get("selected_project") or "No selected project"
    decision = strategy.get("decision", "Not available")
    decision_label = {
        "upgrade_existing_resume_project": "Upgrade an existing resume project",
        "upgrade_existing_project": "Upgrade an existing resume project",
        "fork_and_modify_new_github_project": "Fork and modify a new GitHub project",
    }.get(decision, decision)

    left, right = st.columns([1, 1])
    left.metric("Recommended decision", decision_label)
    right.metric("Selected project", selected)

    st.markdown("**Selected project**")
    st.write(selected)

    st.markdown("**Rationale**")
    st.write(strategy.get("rationale", ""))

    st.markdown("**Upgrade or fork?**")
    st.write(decision_label)

    st.markdown("**1-2 week modification roadmap**")
    for phase in _as_list(strategy.get("roadmap_1_2_weeks")):
        days = phase.get("days", "Next")
        goal = phase.get("goal", "")
        st.markdown(f"**Days {days}: {goal}**")
        for task in _as_list(phase.get("tasks")):
            st.markdown(f"- {task}")

    st.markdown("**Resume bullets**")
    for bullet in _as_list(strategy.get("resume_bullets")):
        st.markdown(f"- {bullet}")

    st.markdown("**Completion standard**")
    for standard in _as_list(strategy.get("completion_standard")):
        st.markdown(f"- {standard}")

    st.markdown("**Interview questions with expected answer points**")
    for item in _as_list(strategy.get("interview_followups")):
        st.markdown(f"**{item.get('question', 'Interview question')}**")
        for point in _as_list(item.get("expected_answer_points")):
            st.markdown(f"- {point}")

    st.markdown("**Risks and limitations**")
    risks = _as_list(strategy.get("risks"))
    for risk in risks or ["Heuristic scoring is README- and metadata-based, so validate the repository manually before investing time."]:
        st.markdown(f"- {risk}")

    with st.expander("Raw career strategy JSON"):
        st.json(strategy)


def _render_project_recommendations(top_projects: list[dict]) -> None:
    st.subheader("Top project recommendations")
    if not top_projects:
        st.warning("No project recommendations were produced.")
        return

    summary_rows = [
        {
            "name": _project_name(project),
            "final_score": project.get("final_score"),
            "covered_gaps": ", ".join(project.get("covered_skill_gaps", [])),
            "url": _project_url(project),
        }
        for project in top_projects
    ]
    st.dataframe(summary_rows, width="stretch")

    score_keys = [
        "final_score",
        "skill_gap_coverage",
        "resume_differentiation",
        "modification_potential",
        "feasibility",
        "interview_defensibility",
        "repo_quality",
    ]
    for index, project in enumerate(top_projects, start=1):
        with st.expander(f"#{index} {_project_name(project)}", expanded=index == 1):
            _show_project_link(project)
            cols = st.columns(4)
            for offset, key in enumerate(score_keys):
                cols[offset % 4].metric(key, _score(project, key))

            course_risk = project.get("course_like_risk", {})
            st.markdown("**Course-like risk**")
            st.write(course_risk.get("risk_level", "unknown"))
            st.markdown("**Course-like signals**")
            st.write(_signals_text(course_risk.get("signals", [])))
            st.markdown("**Covered gaps**")
            st.write(_signals_text(project.get("covered_skill_gaps", [])))
            st.markdown("**Modification suggestions**")
            suggestions = project.get("modification_suggestions") or project.get("suggested_modifications") or []
            if suggestions:
                for suggestion in _as_list(suggestions):
                    st.markdown(f"- {suggestion}")
            else:
                st.write(project.get("evaluation_reason", "No explicit suggestions were generated."))

            with st.expander("Raw project JSON"):
                st.json(project)


def _derive_search_signals(projects: list[dict]) -> dict:
    return {
        "stale_repo": {
            "count": sum(1 for project in projects if "repository appears stale" in project.get("evaluation_reason", "")),
            "examples": [
                _project_name(project)
                for project in projects
                if "repository appears stale" in project.get("evaluation_reason", "")
            ][:5],
        },
        "weak_relevance": {
            "count": sum(1 for project in projects if project.get("subscores", {}).get("skill_gap_coverage", 0) < 4),
            "examples": [
                _project_name(project)
                for project in projects
                if project.get("subscores", {}).get("skill_gap_coverage", 0) < 4
            ][:5],
        },
        "course_like": {
            "count": sum(1 for project in projects if project.get("course_like_risk", {}).get("is_course_like")),
            "examples": [
                _project_name(project)
                for project in projects
                if project.get("course_like_risk", {}).get("is_course_like")
            ][:5],
        },
        "duplicate_repo": {
            "count": sum(1 for project in projects if any(project.get("memory_penalty", {}).values())),
            "examples": [
                _project_name(project)
                for project in projects
                if any(project.get("memory_penalty", {}).values())
            ][:5],
        },
        "readme_quality": {
            "count": sum(1 for project in projects if len(project.get("readme") or "") < 200 or len(project.get("readme") or "") > 30000),
            "examples": [
                _project_name(project)
                for project in projects
                if len(project.get("readme") or "") < 200 or len(project.get("readme") or "") > 30000
            ][:5],
        },
    }


def _render_search_reflection(report: dict) -> None:
    st.subheader("Search reflection")
    reflection = report.get("quality_flags", {}).get("project_search", {})
    projects = report.get("top_projects", [])
    signals = reflection.get("signals") or _derive_search_signals(projects)

    cols = st.columns(3)
    cols[0].metric("Search quality score", reflection.get("quality_score", "N/A"))
    cols[1].metric("Retry triggered", "Yes" if reflection.get("retry_triggered") or reflection.get("is_low_quality") else "No")
    cols[2].metric("Flags", len(reflection.get("flags", [])))
    st.write(reflection.get("summary", "No search reflection was captured."))

    signal_rows = [
        ("Stale repo signals", signals.get("stale_repo", {})),
        ("Weak relevance signals", signals.get("weak_relevance", {})),
        ("Course-like repo signals", signals.get("course_like", {})),
        ("Duplicate repo signals", signals.get("duplicate_repo", {})),
        ("README quality signals", signals.get("readme_quality", {})),
    ]
    for label, signal in signal_rows:
        count = signal.get("count", signal.get("empty_count", 0) + signal.get("too_large_count", 0))
        st.markdown(f"**{label}: {count}**")
        st.write(_signals_text(signal.get("examples", [])))


def _render_llm_status(report: dict) -> None:
    st.subheader("LLM mode")
    quality = report.get("quality_flags", {})
    qwen = quality.get("qwen", {})
    strategy_quality = quality.get("strategy_quality", {})
    cols = st.columns(4)
    cols[0].metric("Qwen active", "Yes" if qwen.get("available") else "No")
    cols[1].metric("Model", qwen.get("model") or QWEN_MODEL)
    cols[2].metric("Strategy quality", strategy_quality.get("score", "N/A"))
    cols[3].metric("Revision performed", "Yes" if strategy_quality.get("revision_performed") else "No")
    context_cols = st.columns(3)
    context_cols[0].metric("Strategy context truncated", "Yes" if quality.get("strategy_context_truncated") else "No")
    context_cols[1].metric("Projects sent to Qwen", quality.get("strategy_projects_passed_to_llm", "N/A"))
    context_cols[2].metric("Strategy context size", quality.get("strategy_context_size", "N/A"))
    if strategy_quality.get("fallback_used"):
        fallback_reason = strategy_quality.get("fallback_reason") or strategy_quality.get("summary", "Qwen unavailable.")
        st.info(f"Deterministic strategy fallback used: {fallback_reason}")


def _render_llm_supervisor(report: dict) -> None:
    st.subheader("LLM Supervisor")
    quality = report.get("quality_flags", {})
    trace = quality.get("supervisor_decision_trace", [])
    signal = quality.get("project_search_supervisor_signal", {})
    instructions = quality.get("agent_instructions", {})

    cols = st.columns(4)
    cols[0].metric("Mode", quality.get("supervisor_mode", "llm_direct_no_rule_fallback"))
    cols[1].metric("Decision failed", "Yes" if quality.get("supervisor_decision_failed") else "No")
    cols[2].metric("Search quality", signal.get("quality_level", "N/A"))
    cols[3].metric("Recommended route", signal.get("recommended_route", "N/A"))

    if trace:
        st.dataframe(
            [
                {
                    "step": index,
                    "source": item.get("source"),
                    "llm_action": item.get("llm_action"),
                    "final_action": item.get("final_action"),
                    "confidence": item.get("confidence"),
                    "decision_failure_reason": item.get("decision_failure_reason"),
                }
                for index, item in enumerate(trace, start=1)
            ],
            width="stretch",
        )
    else:
        st.info("No LLM supervisor trace was captured.")

    with st.expander("Supervisor signal and instructions"):
        st.markdown("**Project search supervisor signal**")
        st.json(signal)
        st.markdown("**Agent instructions**")
        st.json(instructions)


def _render_skill_priorities(report: dict) -> None:
    st.subheader("Skill priorities")
    priorities = report.get("skill_priorities", report.get("skill_gaps", []))
    if not priorities:
        st.info("No skill priorities were produced.")
        return
    rows = [
        {
            "skill": item.get("skill"),
            "canonical_skill": item.get("canonical_skill", item.get("skill")),
            "resume_status": item.get("resume_status"),
            "priority_type": item.get("priority_type"),
            "priority_score": item.get("priority_score", item.get("priority")),
            "query_terms": ", ".join(str(term) for term in item.get("query_terms", [])[:5]),
        }
        for item in priorities
    ]
    st.dataframe(rows, width="stretch")


def _render_agent_traces(report: dict) -> None:
    st.subheader("Expert agent traces")
    quality = report.get("quality_flags", {})
    react_trace = quality.get("project_react_trace", [])
    reflection_trace = quality.get("strategy_reflection_trace", [])

    if react_trace:
        st.markdown("**ProjectAgent bounded ReAct trace**")
        st.dataframe(
            [
                {
                    "round": step.get("round"),
                    "action": step.get("action"),
                    "observation": json.dumps(step.get("observation", {}), ensure_ascii=True)[:500],
                }
                for step in react_trace
            ],
            width="stretch",
        )
    else:
        st.info("No ProjectAgent ReAct trace was captured.")

    if reflection_trace:
        st.markdown("**CareerStrategyAgent reflection trace**")
        st.dataframe(
            [
                {
                    "phase": step.get("phase"),
                    "round": _trace_round(step.get("round")),
                    "qwen_ok": step.get("qwen_ok"),
                    "error": step.get("error"),
                    "raw_preview": step.get("raw_preview", ""),
                }
                for step in reflection_trace
            ],
            width="stretch",
        )
    else:
        st.info("No CareerStrategyAgent reflection trace was captured.")

    with st.expander("Raw expert agent trace JSON"):
        st.markdown("**ProjectAgent ReAct trace**")
        st.json(react_trace)
        st.markdown("**CareerStrategyAgent reflection trace**")
        st.json(reflection_trace)


def _render_trace(report: dict, result: dict) -> None:
    st.subheader("Supervisor trace")
    messages = report.get("messages", [])
    if not messages:
        st.info("No trace messages were captured.")
        return

    trace_rows = []
    for index, message in enumerate(messages, start=1):
        content = message.get("content", "")
        next_action = ""
        if "Next action:" in content:
            next_action = content.split("Next action:", 1)[1].strip().rstrip(".")
        trace_rows.append(
            {
                "step": index,
                "role": message.get("role", "unknown"),
                "next_action": next_action,
                "routing_reason": content,
            }
        )
    st.dataframe(trace_rows, width="stretch")

    with st.expander("Trace snapshots"):
        st.markdown("**Quality flags snapshot**")
        st.json(report.get("quality_flags", {}))
        st.markdown("**Retry count snapshot**")
        st.json(result.get("retry_count", {}))
        st.markdown("**Raw trace JSON**")
        st.json(messages)


with st.sidebar:
    st.header("Inputs")
    use_sample = st.checkbox("Use sample data", value=True)
    target_role = st.text_input("Target role", value="AI Agent Intern")
    resume_upload = st.file_uploader("Upload resume", type=["pdf", "txt"])

default_resume = _load_sample_resume() if use_sample else ""
default_jds = _load_sample_jobs() if use_sample else ""

resume_source_text = default_resume
resume_metadata = manual_resume_metadata(default_resume)
if resume_upload is not None:
    try:
        extraction = extract_resume_file(resume_upload, resume_upload.name)
    except Exception as exc:
        st.error(f"Could not extract resume text: {exc}")
        st.stop()
    resume_source_text = extraction.text
    resume_metadata = extraction.metadata
    if resume_metadata.get("extraction_warning"):
        st.warning(resume_metadata["extraction_warning"])

resume_text = st.text_area("Resume text", value=resume_source_text, height=260)
if resume_upload is None:
    resume_metadata = manual_resume_metadata(resume_text)
else:
    resume_metadata = {**resume_metadata, "char_count": len(resume_text)}

jd_blob = st.text_area("Job descriptions", value=default_jds, height=260)
user_feedback_raw = st.text_area("Optional feedback JSON", value="", height=100)

if st.button("Evaluate projects", type="primary"):
    jd_texts = [chunk.strip() for chunk in jd_blob.split("---JD---") if chunk.strip()]
    feedback = None
    if user_feedback_raw.strip():
        try:
            feedback = json.loads(user_feedback_raw)
        except json.JSONDecodeError as exc:
            st.error(f"Feedback JSON is invalid: {exc}")
            st.stop()

    with st.spinner("Running LangGraph supervisor and expert agents..."):
        result = run_career_agent(
            {
                "resume_text": resume_text,
                "resume_input_metadata": resume_metadata,
                "jd_texts": jd_texts,
                "target_role": target_role,
                "user_feedback": feedback,
            }
        )

    report = result.get("final_report", result)
    github_error = report.get("quality_flags", {}).get("github_error")
    if github_error:
        st.error(github_error)

    _render_skill_priorities(report)

    top_projects = report.get("top_projects", [])
    _render_llm_status(report)
    _render_llm_supervisor(report)
    _render_project_recommendations(top_projects)
    _render_career_strategy(report.get("career_strategy", {}))
    _render_search_reflection(report)
    _render_agent_traces(report)
    _render_trace(report, result)

    with st.expander("Raw final report JSON"):
        st.json(report)
