# Career Agent

Career Agent is a LangGraph-based multi-agent system for evaluating whether a GitHub project is worth doing for a target AI Agent internship role.

It uses a supervisor architecture:

`START -> load_memory -> supervisor -> selected_agent -> supervisor -> selected_agent -> ... -> final_report`

The supervisor routes among fixed actions:

- `PARSE_INFO`
- `SEARCH_AND_EVALUATE_PROJECTS`
- `GENERATE_CAREER_STRATEGY`
- `UPDATE_MEMORY`
- `FINAL_REPORT`

## Agents

- `InfoParserAgent` parses resume text, aggregates job descriptions, and computes skill gaps with structured deterministic extraction.
- `ProjectAgent` uses a bounded internal ReAct loop: generate/refine queries, search GitHub, fetch READMEs, score projects, reflect on quality, and stop after good results or 3 rounds.
- `CareerStrategyAgent` uses Reflection/Self-Critique: draft a strategy from compact project evidence, critique it against portfolio-readiness criteria, revise when needed, and return structured JSON.

The top-level supervisor remains a global fixed-action router. Deterministic scoring and SQLite memory remain rule-based reliability anchors; Qwen can suggest query refinements and strategy text, but it cannot overwrite deterministic project scores.

## Memory

SQLite memory stores:

- recommendation history
- user feedback
- filtering rules
- preference rules

Memory affects recommendations by avoiding rejected repositories, penalizing repeated recommendations, and exposing preference/filter rules to the scoring layer.

## Setup

```bash
cd career_agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional GitHub token:

```bash
set GITHUB_TOKEN=your_token_here
```

Optional Qwen/DashScope configuration:

```bash
set DASHSCOPE_API_KEY=your_dashscope_key_here
set QWEN_MODEL=qwen-plus
set QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

If `DASHSCOPE_API_KEY` is not set, Qwen mode is unavailable and the agents fall back to deterministic behavior. CareerStrategyAgent sends Qwen compact project evidence summaries rather than raw README content or full repository metadata, and it records context size, truncation, and fallback reasons in the final report.

## Run

Normal Streamlit demo run:

```bash
streamlit run app.py
```

Debug run with detailed routing and node internals in Windows PowerShell:

```powershell
$env:LOG_LEVEL="DEBUG"
streamlit run app.py
```

Use `LOG_LEVEL=WARNING` to suppress most console logs.

The Streamlit dashboard is organized for demo review:

- Qwen mode status, model name, strategy quality score, and fallback status
- strategy context size, truncation status, and number of projects passed to Qwen
- readable career strategy sections for the decision, selected project, rationale, roadmap, resume bullets, interview prep, and risks
- top project recommendation expanders with score breakdowns, covered gaps, course-like signals, modification guidance, and clickable GitHub URLs
- search reflection metrics for quality score, retry status, stale repositories, weak relevance, course-like repositories, duplicates, and README quality
- ProjectAgent ReAct trace and CareerStrategyAgent reflection trace
- supervisor trace table with step numbers, roles, next actions, routing text, plus expandable quality flag and retry snapshots
- raw strategy, project, trace, and final report JSON remain available in expanders for debugging without dominating the main page

CLI sample run:

```bash
python main.py
```

## Test

```bash
pytest
```

## Project Plan

`PLAN.md` is maintained as the current source of truth for project status. It should be updated in place after each development iteration, keeping next priorities, open issues, fixed issues, and limitations concise and current instead of appending session changelog entries.

## Notes

The current version keeps parsing, scoring, memory, and supervisor routing deterministic. Qwen is optional and is used only inside bounded ProjectAgent query refinement and CareerStrategyAgent reflection. Strategy reflection uses compact evidence summaries to reduce timeout risk; invalid, timed-out, or unavailable Qwen responses fall back to deterministic behavior. The GitHub integration is real where network access and API rate limits allow it. If GitHub fails, the error is surfaced in state and in Streamlit instead of hidden behind excessive fallback logic.
