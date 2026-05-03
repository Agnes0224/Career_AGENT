# Career Agent Plan

## Current Status

- LangGraph workflow is implemented and runnable from CLI and Streamlit, with an LLM-powered supervisor that directly controls routing through schema and guardrail validation.
- Resume/JD parsing, GitHub project search, project scoring, strategy generation, and SQLite memory are working with deterministic reliability anchors.
- Optional Qwen integration supports supervisor routing, ProjectAgent query refinement, and CareerStrategyAgent reflection with provider structured output, Pydantic validation, tolerant JSON parsing backup, partial-Qwen degradation, and deterministic fallback inside strategy generation.
- Streamlit dashboard presents Qwen status, LLM supervisor decisions, strategy context metrics, strategy, project rankings, search reflection, expert-agent traces, and supervisor trace in a readable demo format.
- GitHub API reliability, query sanitization, and logging have been improved, but recommendations still depend heavily on README quality and API availability.
- Next work should focus on validating LLM supervisor behavior with real credentials, adding full-graph integration coverage, richer feedback controls, and stronger repository analysis beyond README metadata.

## Implemented

- Project skeleton with the requested directory structure.
- Shared `CareerAgentState` TypedDict and message utilities.
- LangGraph graph with LLM-powered supervisor routing.
- LLM-powered supervisor with compact state context, Pydantic decision schema, confidence thresholding, hard guardrails, decision-failure tracing, and direct routing when decisions are valid.
- Supervisor agent-instruction channel for downstream ProjectAgent and CareerStrategyAgent behavior.
- Resume and job-description parsing with skill-gap computation.
- Qwen client wrapper for DashScope's OpenAI-compatible API using the OpenAI SDK.
- Optional Qwen `json_schema` response format with automatic one-time fallback to `json_object` when the provider/model rejects schema mode.
- Pydantic-validated CareerStrategy output schema for decision, selected project, rationale, roadmap, resume bullets, interview followups, completion standards, and risks.
- Robust Qwen JSON parsing for fenced JSON, prose-wrapped objects, stringified JSON objects, single-object arrays, and trailing commas.
- Bounded ProjectAgent ReAct loop with allowlisted actions, max 3 search rounds, query refinement, and compact trace output.
- ProjectAgent supervisor signal summarizing search status, quality level, candidate/evaluated counts, top and average score, blocking/recoverable issues, recommended route, and top-project snapshots.
- ProjectAgent query generation now consumes supervisor focus skills, search strategy, and avoid-pattern instructions.
- CareerStrategyAgent Reflection/Self-Critique loop with max 2 reflection rounds, strategy quality metadata, revision trace, and deterministic fallback.
- CareerStrategyAgent strategy context and deterministic fallback now consume supervisor strategy mode, preferred decision, required risk disclosure, and completion-standard focus instructions.
- CareerStrategyAgent preserves a valid Qwen draft when critique/revision calls fail, records degraded quality metadata, and uses a smaller revision payload.
- CareerStrategyAgent validates Qwen strategy outputs through Pydantic and only returns stable schema data to Streamlit.
- Compact CareerStrategyAgent Qwen context builder with project evidence summaries, README exclusion, top-project limits, truncation guard, context-size metadata, project-count metadata, and fallback reasons.
- GitHub REST API search, README fetching, shared HTTP session, TLS retry configuration, and API error surfacing.
- GitHub query sanitization for deterministic, Qwen-refined, and outbound API search queries to avoid unsupported boolean-heavy searches.
- Project scoring with weighted factors for skill coverage, differentiation, stars, recent activity, feasibility, and engagement.
- Course-like/toy-project risk detection.
- Search reflection checks for stale repositories, weak relevance, course assignments, empty README, excessive README size, and duplicate recommendation history.
- Search reflection metadata for dashboard quality score, retry status, and categorized signal examples.
- SQLite memory for recommendation history, feedback, preference rules, and filtering rules.
- Streamlit dashboard with Qwen status, LLM supervisor decisions, project search supervisor signal, agent instructions, strategy context metrics, readable strategy sections, recommendation details, search reflection, expert traces, supervisor trace, and raw debug expanders.
- Centralized `LOG_LEVEL`-controlled logging with concise default INFO output and DEBUG diagnostics.
- Sample resume and 10 sample job descriptions.
- Basic tests for scoring, memory, and GitHub tool behavior.
- Mocked Qwen/ReAct/Reflection tests for LLM supervisor routing, fail-closed behavior, guardrails, ProjectAgent query refinement, instruction-aware query generation, supervisor search signal creation, stop conditions, invalid action guardrails, deterministic score protection, CareerStrategyAgent compact context construction, instruction-aware deterministic fallback, context truncation, timeout fallback, revision timeout degradation, provider structured output requests, schema validation fallback, revision flow, and invalid JSON fallback.
- LLM helper tests for `json_schema` success and `json_schema` rejection with `json_object` retry.
- LLM parser regression tests for malformed-but-recoverable Qwen JSON responses.

## Partially Implemented

- Memory preference and filtering rules are loaded and available, but only rejected/repeated repository behavior directly affects ranking.
- Qwen semantic parsing for InfoParserAgent is deferred; parsing remains deterministic.
- LLM supervisor behavior is implemented without rule-based route fallback, but live behavior still needs calibration with real Qwen credentials and representative user data.

## Not Implemented Yet

- Multi-user authentication.
- Vector database memory.
- Repository code analysis beyond README and metadata.
- Rich Streamlit feedback UI for accepting/rejecting individual recommendations and saving preference rules.
- Full-graph integration tests with complete mocked GitHub and Qwen response sequences.

## Fixed Issues

- GitHub HTTPS/SSL reliability improved through a shared session, TLS 1.2 adapter, proxy-compatible TLS configuration, and retry policy.
- GitHub Search API 422 failures from excessive `AND / OR / NOT` operators fixed by centralizing query sanitization.
- Streamlit trace dataframe Arrow conversion failure fixed by normalizing mixed `round` values.
- CareerStrategyAgent revise timeout no longer discards a valid Qwen draft and falls back only when the initial draft is unavailable or invalid.
- Streamlit career strategy rendering consumes only validated stable strategy schema instead of applying scattered type fixes.
- Streamlit deprecated container width usage fixed with `width="stretch"`.
- Console logging verbosity reduced through centralized `LOG_LEVEL` configuration.
- Supervisor GitHub retry loop replaced with bounded ProjectAgent internal ReAct search rounds to avoid repeated outer retries.
- LLM supervisor routing now fails closed to FINAL_REPORT on invalid actions, low-confidence decisions, premature memory updates, unavailable LLM responses, and unbounded supervisor loops instead of falling back to the old rule-based route.

## Open Issues

- Local GitHub and LLM supervisor flows still need confirmation in the target network environment with real credentials.
- Enterprise proxies or custom CA bundles may still cause GitHub API failures in some environments.

## Known Limitations

- GitHub unauthenticated rate limits can be hit quickly; set `GITHUB_TOKEN` for better reliability.
- Qwen mode requires `DASHSCOPE_API_KEY`; without it, the supervisor fails closed to a final report while downstream agents still use their own deterministic fallbacks when reached.
- CareerStrategyAgent Qwen calls use compact summaries, but very large or unusual inputs may still need provider timeout tuning through `QWEN_TIMEOUT_SECONDS`.
- Deterministic skill extraction depends on a fixed keyword list and limited synonym handling.
- README-only evaluation can miss strong projects with sparse documentation or overrate polished but shallow repositories.
- Scoring is heuristic and should be calibrated with real internship outcomes.
- Memory currently influences ranking only in limited ways.

## Next Priorities

1. Confirm GitHub, Qwen, and LLM supervisor flows locally with real credentials.
2. Add full-graph integration tests covering supervisor/Qwen/ReAct/Reflection flows with mocked GitHub and Qwen responses.
3. Add Streamlit feedback controls and memory-aware reranking.
4. Add repository file-tree inspection.
5. Expand skill ontology and synonym normalization.

## Verification Checklist

- `python -m pytest`
- `python -u main.py`
- `streamlit run app.py`
