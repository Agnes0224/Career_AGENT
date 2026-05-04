# Career Agent Plan

## Current Status

- LangGraph workflow is implemented and runnable from CLI and Streamlit, with an LLM-powered supervisor that directly controls routing through schema and guardrail validation.
- LLM-only structured Resume/JD parsing, canonical skill-priority ranking, PDF/TXT resume upload text extraction, GitHub project search, project scoring, strategy generation, and SQLite memory are working with explicit failure reporting and deterministic reliability anchors where appropriate.
- Optional Qwen integration supports supervisor routing, LLM-only InfoParser parsing, ProjectAgent query refinement, resume-vs-GitHub project comparison, and CareerStrategyAgent reflection with provider structured output, Pydantic validation, tolerant JSON parsing backup, partial-Qwen degradation, and deterministic fallback inside strategy generation.
- Streamlit dashboard supports manual/sample resume input plus TXT and text-based PDF resume upload, and presents Qwen status, LLM supervisor decisions, strategy context metrics, strategy, project rankings, search reflection, expert-agent traces, and supervisor trace in a readable demo format.
- GitHub API reliability, query sanitization, and logging have been improved, but recommendations still depend heavily on README quality and API availability.
- Next work should focus on validating LLM supervisor, canonical skill-priority ranking, and LLM-only InfoParser behavior with real credentials, adding full-graph integration coverage, richer feedback controls, and stronger repository analysis beyond README metadata.

## Handoff Notes

- Current routing baseline is LLM-first and fail-closed: the supervisor no longer falls back to the old rule-based action selector. Invalid, unavailable, low-confidence, or guardrail-violating LLM decisions route to `FINAL_REPORT` with decision-failure trace metadata.
- Current parsing baseline is LLM-only: InfoParser no longer falls back to keyword parsing. Missing `DASHSCOPE_API_KEY`, invalid Qwen output, schema validation failure, or parsing errors should surface through `quality_flags["info_parse_error"]`.
- Current skill model is priority-based and canonicalized: `skill_priorities` is the main downstream input for project search and strategy generation; `skill_gaps` is retained only as the strict subset of truly missing JD-required skills.
- Current resume upload support is input-boundary only: TXT and text-based PDF files are converted to `resume_text` plus `resume_input_metadata`; scanned/image-only PDF resumes are intentionally unsupported until OCR is added.
- Current resume-vs-GitHub comparison is LLM semantic comparison over compact evidence, not embedding similarity, vector search, chunking, or RAG.
- Last known automated regression baseline: `python -m pytest` passed with 56 tests after the LLM supervisor, LLM-only InfoParser, PDF/TXT upload, resume-vs-GitHub comparison, skill-priority, and skill-canonicalization changes.
- Recommended next handoff entry point: run real-credential smoke tests first, then add complete mocked full-graph integration tests before expanding memory/RAG/OCR features.

## Implemented

- Project skeleton with the requested directory structure.
- Shared `CareerAgentState` TypedDict and message utilities.
- LangGraph graph with LLM-powered supervisor routing.
- LLM-powered supervisor with compact state context, Pydantic decision schema, confidence thresholding, hard guardrails, decision-failure tracing, and direct routing when decisions are valid.
- Supervisor agent-instruction channel for downstream ProjectAgent and CareerStrategyAgent behavior.
- LLM-only Resume/JD parser with structured candidate profile, structured role requirements, complete resume project portraits, Pydantic validation, and explicit parse failure reporting without keyword fallback.
- Resume file extraction helper for TXT and text-based PDF uploads using `pdfplumber`, with extraction metadata for input type, page count, character count, empty pages, and warnings.
- Resume input metadata is passed through graph state, final reports, and InfoParser Qwen payloads so PDF layout/extraction warnings can guide parsing.
- Skill-priority computation ranks JD-required skills by role frequency, importance, and resume evidence strength, while `skill_gaps` remains a strict subset for truly missing skills.
- Deterministic skill canonicalization normalizes high-value AI Agent aliases such as `RAG`, `Retrieval-Augmented Generation`, and `检索增强生成` into one skill target with query terms.
- Qwen client wrapper for DashScope's OpenAI-compatible API using the OpenAI SDK.
- Optional Qwen `json_schema` response format with automatic one-time fallback to `json_object` when the provider/model rejects schema mode.
- Pydantic-validated CareerStrategy output schema for decision, selected project, rationale, roadmap, resume bullets, interview followups, completion standards, and risks.
- Robust Qwen JSON parsing for fenced JSON, prose-wrapped objects, stringified JSON objects, single-object arrays, and trailing commas.
- Bounded ProjectAgent ReAct loop with allowlisted actions, max 3 search rounds, query refinement, and compact trace output.
- ProjectAgent supervisor signal summarizing search status, quality level, candidate/evaluated counts, top and average score, blocking/recoverable issues, recommended route, and top-project snapshots.
- ProjectAgent query generation now consumes canonical skill priorities plus supervisor focus skills, search strategy, and avoid-pattern instructions, with layered queries for portfolio-quality, weak/missing skill, and agent-context retrieval.
- ProjectAgent LLM resume-vs-GitHub comparison using structured resume project portraits and compact GitHub project evidence, without embeddings, vector stores, or RAG.
- Project scoring now incorporates LLM comparison signals for duplicate resume risk, new skill value, differentiation opportunities, and comparison failure status.
- CareerStrategyAgent Reflection/Self-Critique loop with max 2 reflection rounds, strategy quality metadata, revision trace, and deterministic fallback.
- CareerStrategyAgent strategy context and deterministic fallback now consume canonical skill priorities plus supervisor strategy mode, preferred decision, required risk disclosure, and completion-standard focus instructions.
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
- Streamlit dashboard with resume PDF/TXT upload, editable extracted-text preview, canonical skill priorities, Qwen status, LLM supervisor decisions, project search supervisor signal, agent instructions, strategy context metrics, readable strategy sections, recommendation details, search reflection, expert traces, supervisor trace, and raw debug expanders.
- Centralized `LOG_LEVEL`-controlled logging with concise default INFO output and DEBUG diagnostics.
- Sample resume and 10 sample job descriptions.
- Basic tests for scoring, memory, and GitHub tool behavior.
- Mocked Qwen/ReAct/Reflection tests for LLM-only InfoParser success/failure, structured Chinese project parsing, structured skill-priority computation, skill alias canonicalization, LLM supervisor routing, fail-closed behavior, guardrails, ProjectAgent query refinement, canonical priority-aware and instruction-aware query generation, resume-vs-GitHub comparison, supervisor search signal creation, stop conditions, invalid action guardrails, deterministic score protection, CareerStrategyAgent compact context construction, instruction-aware deterministic fallback, context truncation, timeout fallback, revision timeout degradation, provider structured output requests, schema validation fallback, revision flow, and invalid JSON fallback.
- Resume file extraction tests for TXT decoding, empty TXT warnings, mocked PDF page extraction, empty PDF text warnings, and manual metadata.
- LLM helper tests for `json_schema` success and `json_schema` rejection with `json_object` retry.
- LLM parser regression tests for malformed-but-recoverable Qwen JSON responses.

## Partially Implemented

- Memory preference and filtering rules are loaded and available, but only rejected/repeated repository behavior directly affects ranking.
- LLM supervisor behavior is implemented without rule-based route fallback, but live behavior still needs calibration with real Qwen credentials and representative user data.
- LLM-only InfoParser and project comparison are implemented, but live parsing/comparison quality still needs calibration with real resumes and target job descriptions.

## Not Implemented Yet

- Multi-user authentication.
- Vector database memory.
- Embedding-based similarity or RAG over resume/GitHub content.
- OCR for scanned/image-only PDF resumes.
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
- InfoParser now avoids brittle keyword-only parsing and fails explicitly when LLM structured parsing is unavailable or invalid.
- Resume input now supports text-based PDF/TXT upload and exposes extraction warnings instead of silently sending empty PDF text to the graph.
- Skill selection now prioritizes JD demand and resume evidence depth instead of searching only for completely missing skills.
- Skill aliases now canonicalize common AI Agent terms before priority ranking and GitHub query generation.

## Open Issues

- Local GitHub and LLM supervisor flows still need confirmation in the target network environment with real credentials.
- LLM-only InfoParser and resume-vs-GitHub comparison need quality checks with Chinese and English real resumes.
- Canonical skill priority scoring needs calibration against real JD sets and resume evidence strength examples.
- Text-based PDF extraction needs validation across common resume templates and Chinese PDF fonts.
- Enterprise proxies or custom CA bundles may still cause GitHub API failures in some environments.

## Known Limitations

- GitHub unauthenticated rate limits can be hit quickly; set `GITHUB_TOKEN` for better reliability.
- Qwen mode requires `DASHSCOPE_API_KEY`; without it, the supervisor and InfoParser fail closed or report parse failure instead of silently falling back to keyword parsing.
- CareerStrategyAgent Qwen calls use compact summaries, but very large or unusual inputs may still need provider timeout tuning through `QWEN_TIMEOUT_SECONDS`.
- Historical deterministic resume parsing remains in `tools/resume_tool.py` for utility/tests, but InfoParserAgent no longer uses it as fallback.
- Skill canonicalization is deterministic and intentionally small; broader skill ontology coverage and advanced synonym handling still need future expansion.
- Resume-vs-GitHub project comparison is LLM-based over compact summaries; it is not embedding similarity and can still miss subtle overlap.
- PDF support is text-extraction only; scanned/image-only resumes require future OCR support.
- README-only evaluation can miss strong projects with sparse documentation or overrate polished but shallow repositories.
- Scoring is heuristic and should be calibrated with real internship outcomes.
- Memory currently influences ranking only in limited ways.

## Next Priorities

1. Confirm GitHub, Qwen, LLM supervisor, LLM-only InfoParser, canonical skill priorities, PDF/TXT upload, and resume-vs-GitHub comparison flows locally with real credentials.
2. Add full-graph integration tests covering supervisor/Qwen/ReAct/Reflection flows with mocked GitHub and Qwen responses.
3. Add Streamlit feedback controls and memory-aware reranking.
4. Add repository file-tree inspection.
5. Expand skill ontology and synonym normalization beyond the first deterministic alias map.

## Verification Checklist

- `python -m pytest`
- `python -u main.py`
- `streamlit run app.py`
