# Talent Market Scout Backend Architecture

This guide explains what the assessment asks the backend to do and how this project does it. It is written for readers who may not have used LangGraph before. The backend accepts a job-market question, clarifies it when needed, waits for approval before searching, analyzes real job postings, and returns a structured report with evidence and limitations.

## Architecture at a glance

```mermaid
flowchart LR
    A[FastAPI start / resume / status] --> B[Guardrail on every turn]
    B -->|Ambiguous| C[Clarification pause]
    C -->|Resume with answer| B
    B -->|Clear request| D[Estimate query tokens]
    D -->|Over limit only| E[Compress query]
    D -->|Within limit| F[Prepare search plan]
    E --> F
    F --> G[Search-plan approval pause]
    G -->|Resume approve or edit| B
    B -->|Approved plan| H[Adzuna and Himalayas tools]
    H --> I[Normalize, merge, and filter postings]
    I -->|Sparse results and no source errors| J[Broaden within attempt limit]
    J --> H
    I --> K[Parallel analysis batches]
    K --> L[Validated JSON and Markdown report]
```

Think of the **StateGraph** as a flowchart that runs code. Each box is a step, and each arrow is a rule that chooses what happens next. The graph’s shared **state** is like a notebook for one search: it holds the request, questions and answers, proposed plan, job results, errors, analysis, and report. A `thread_id` names that notebook. A SQLite **checkpoint** saves it so the graph can stop for a person and continue later from the same point.

### Plain-language terms

- **Typed state (`TypedDict`):** a Python description of which named values the graph’s notebook may contain, and what kind of value each one should be.
- **Pydantic schema:** field rules used to parse and validate JSON. For example, these rules check that a work mode is allowed and evidence IDs are strings.
- **LangChain tool / LangGraph `ToolNode`:** a normal Python function given a standard tool interface, plus the graph component that executes those functions. Here the functions call job APIs.
- **`Send` and reducer:** `Send` starts the same analysis step for several posting batches at once. The append reducer collects each batch’s results into the shared state.
- **Structured output:** a model response requested in a known JSON shape and checked against a schema, instead of accepting unvalidated prose.
- **TTL:** “time to live,” or how many seconds a cached provider response can be reused before it expires.
- **Environment variable:** a setting supplied outside the code, such as an API key, token limit, or database path. `.env` is the local-development file for these settings.

## Exact graph nodes and flow

The picture above is a simplified overview. The real graph has the following named nodes. `START` and `END` are LangGraph’s built-in entry and exit markers; the other names are registered in `build_graph()` in `app/graph.py`.

```mermaid
flowchart TD
    start((START)) --> guardrail["guardrail"]
    guardrail -->|"not allowed"| blocked["blocked"]
    blocked --> finish((END))
    guardrail -->|"unclear; fewer than 3 clarification rounds"| clarify["clarify: interrupt"]
    clarify -. "resume with answer" .-> guardrail
    guardrail -->|"allowed; clarification limit reached or request is clear; no approved plan"| prepare_query["prepare_query"]
    prepare_query -->|"tokens over limit"| compress["compress"]
    prepare_query -->|"tokens within limit"| plan["plan"]
    compress --> plan
    plan --> approve_plan["approve_plan: interrupt"]
    approve_plan -. "resume with approve or edit" .-> guardrail
    guardrail -->|"approved and within limit, or already compressed"| prepare_source_calls["prepare_source_calls"]
    guardrail -->|"approved but over limit and not compressed"| compress
    prepare_source_calls -->|"tool calls exist"| source_tools["source_tools: ToolNode"]
    prepare_source_calls -->|"no source calls"| collect["collect_tool_results"]
    source_tools --> collect
    collect -->|"healthy sources; sparse results; attempts remain"| broaden["broaden"]
    broaden --> prepare_source_calls
    collect -->|"otherwise"| analyze["analyze: dispatcher"]
    analyze -->|"eligible postings: Send batches in parallel"| analyze_batch["analyze_batch"]
    analyze -->|"no eligible postings"| write_brief["write_brief"]
    analyze_batch --> write_brief
    write_brief --> finish
```

| Node | What it does | Where it goes next |
| --- | --- | --- |
| `guardrail` | Reads the current request, conversation, saved preferences, and latest answer/decision. A model extracts fields, checks completeness, and decides whether to block or ask for clarification. | To `blocked`, `clarify`, `prepare_query`, `compress`, or `prepare_source_calls`, depending on the rules below. |
| `clarify` | Calls `interrupt` with up to three questions and saves the graph while it waits. When the user resumes, it records the answer and returns to `guardrail`. | `guardrail` after the answer is submitted. |
| `blocked` | Creates the blocked result and guardrail explanation. | `END`. |
| `prepare_query` | Builds the provider search query from the known role, seniority, and recognized skills, then estimates its token count. | To `compress` if over `MAX_QUERY_TOKENS`; otherwise to `plan`. |
| `compress` | Uses the guardrail/small model to shorten the query while preserving useful search intent. This node runs only when the token estimate is too high. | `plan`. |
| `plan` | Creates a validated `SearchPlan` with scope, sources, warnings, and broadening settings. It resets approval to false. | `approve_plan`. |
| `approve_plan` | Calls `interrupt` and waits for the user to approve or edit the plan. No provider is called yet. | Back to `guardrail` after resume. |
| `prepare_source_calls` | Builds tool calls for the configured and eligible sources. It records missing Adzuna credentials or other source warnings. | To `source_tools` when there are tool calls; otherwise to `collect_tool_results`, which reports that no source is available. |
| `source_tools` | LangGraph `ToolNode` executes the Adzuna and/or Himalayas search functions. | `collect_tool_results`. |
| `collect_tool_results` | Parses each tool response, records source errors, removes off-role results, merges duplicates by posting ID, applies the posting cap, and increments the search-attempt counter. | To `broaden` only when sources succeeded, relevant results are below the minimum, and attempts remain; otherwise to `analyze`. |
| `broaden` | Removes constraints from the search query: first it keeps role and seniority, then it searches the role alone. | `prepare_source_calls` for the next bounded attempt. |
| `analyze` | Dispatch-only node. It filters to market-scope postings and creates one `Send` task for each batch. It does not call the LLM itself. | To parallel `analyze_batch` tasks, or directly to `write_brief` if there are no eligible postings. |
| `analyze_batch` | Sends one posting batch to the main LLM for structured analysis, validates the result, restricts evidence IDs to that batch, and verifies skill counts against the source postings. | Each batch returns to `write_brief`; LangGraph gathers the fan-out results. |
| `write_brief` | Computes and validates final metrics, writes run notes and source scope, saves explicit preferences, and assembles the JSON and Markdown report. | `END`. |

### Conditional routing, in order

1. The graph always starts at `guardrail`. A disallowed request goes to `blocked` and ends. An unclear request goes to `clarify` if fewer than three clarification rounds have been used. Otherwise, the graph proceeds with the known fields.
2. For a request without an approved plan, `guardrail` routes to `prepare_query`. That node counts estimated tokens. A query within the limit goes directly to `plan`; a query above the limit goes through `compress` first. Both paths then create a plan and pause at `approve_plan`.
3. After approval or edit, the graph returns to `guardrail`. It routes to source preparation when the approved query is within the token limit. If an edited query exceeds the limit, it compresses and builds a new plan, which pauses for approval again.
4. `prepare_source_calls` routes to `source_tools` when at least one source is available. If not, collection reports that there is no usable source, and the request fails rather than inventing job data.
5. After each fetch, the graph broadens only if there are no source errors, fewer than `MIN_POSTINGS_FOR_BRIEF` relevant postings, and the search-attempt count is below three. The initial fetch plus at most two broader fetches are allowed. If a source failed, the graph skips broadening and proceeds to analysis with the successful source data and a warning.
6. Analysis fans out to batches of at most `ANALYSIS_BATCH_SIZE` postings using `Send`. Batch results accumulate through the append reducer, then `write_brief` produces the final response. With zero relevant postings, it skips LLM batch analysis and writes a no-evidence brief directly.

Choosing `decision: edit` at the plan pause counts as approval of that edited plan; a second approval is not normally requested. The exception is an edited query that requires compression: compression creates a fresh plan, and that new plan pauses for review before providers are called.

## What the assessment asks for

| Assessment requirement | How this backend meets it |
| --- | --- |
| LangGraph `StateGraph` with typed state | `app/graph.py` defines `ScoutState` as a `TypedDict`. Pydantic models validate API input, plans, postings, model results, and the final report. |
| Human pause using `interrupt` | The graph pauses to ask clarifying questions and pauses again for search-plan review. Resume requests continue the same saved thread. |
| Checkpointing | LangGraph `SqliteSaver` saves graph state in the SQLite database configured by `DATABASE_PATH`. |
| Job APIs called as LangChain tools | Adzuna and Himalayas search functions are `@tool` functions executed by LangGraph’s `ToolNode`. |
| Broaden a search when results are sparse | When sources have not failed and relevant results are below the configured minimum, the graph retries with less restrictive query terms, within a bounded attempt count. |
| Parallel posting analysis | LangGraph’s `Send` API splits postings into batches. An append reducer collects each batch’s results for the final report. |
| Structured report | Pydantic validates the JSON brief. The API also builds readable Markdown with findings, evidence links, confidence, outlook, recommendations, run notes, and source scope. |
| Long-term preference memory (stretch) | LangGraph `SqliteStore` saves explicit currency and work-mode preferences for later runs under the same user ID. |

## A request, step by step

### 1. FastAPI receives and validates the request

`POST /api/v1/market-scout` accepts fields such as role, location, country code, seniority, work mode, currency, extra details, and whether to include Himalayas. Pydantic checks and normalizes the values. FastAPI creates a new `thread_id`, puts the request into the graph’s initial state, and starts the graph. `/docs` is FastAPI’s interactive Swagger page; it can send the same requests as the frontend.

The other endpoints are:

- `POST /api/v1/market-scout/{thread_id}/resume` continues a paused run with clarification answers or a plan decision.
- `GET /api/v1/market-scout/{thread_id}` reads that run’s current status and result.
- `GET /healthz` reports whether the API process is running.

The resume endpoint accepts one of two kinds of input: `{"answers":"..."}` for a clarification pause, or a plan decision. A plan can be approved with `{"decision":"approve"}`. To edit it, send `{"decision":"edit","edited_query":"..."}` or `{"decision":"edit","edited_plan":{...}}`. Do not send both answers and a decision in one request, and an edit must include one edited query or plan. The API checks these combinations before resuming the graph.

Responses use four statuses: `needs_clarification` means the graph is waiting for answers; `needs_approval` means it is waiting for a plan decision; `completed` means a brief is ready; and `blocked` means the guardrail stopped the request. A response may also include the search plan, questions, brief, Markdown report, source names, evidence postings, posting count, token estimate, compression flag, remembered preferences, or error details depending on its status.

### 2. The user ID keeps runs and preferences grouped

The client sends an `X-User-ID` HTTP header on start, resume, and status requests. In the current frontend, a random UUID is created once and saved in browser `localStorage` under `joveo-market-scout-user-id` (with a timestamp-based fallback if UUID generation is unavailable). A shared API helper attaches it to each request; there is no visible ID form field. Swagger lets a caller supply the same header. If omitted, the API uses `local-demo-user`.

The backend accepts IDs from 1 to 128 characters using letters, numbers, periods, underscores, colons, at signs, or hyphens. It stores the ID in graph state, namespaces saved preferences with it, and checks it when someone resumes or reads a thread. Use the same ID for all requests in one user’s workflow; a different ID cannot read or resume that thread. The browser stores one ID per site origin, so a different browser, private window, or cleared site data can create a new ID and will not automatically see the old ID’s preferences or threads. This is an ownership check based on a caller-provided identifier, **not login or authentication**—a caller can choose an ID, so it is not a security boundary by itself.

Only explicit `currency` and `work_mode` choices are remembered. They are saved when a run produces its brief and are used on a later run only when that field is omitted. A value supplied in the current request takes precedence. The response’s `remembered_preferences` field tells the client which saved values were applied.

### 3. A guardrail checks each user turn

The guardrail runs for a new request and again after a user answers a question or makes a plan decision. Here, “every turn” means each new user message or decision, not each status poll. It extracts useful fields from natural language (for example, role, location, seniority, and work mode), applies saved preferences when fields are missing, and decides whether the request is allowed and clear enough to plan. It is a model-assisted quality and safety check, not a guarantee that every value is interpreted correctly.

When `GROQ_API_KEY` is configured, the guardrail uses the configured Groq model (currently `openai/gpt-oss-120b`). Without a Groq key, it uses the configured small model from the main LLM provider. The main analysis model defaults to NVIDIA NIM (`thinkingmachines/inkling-2-mini`); `LLM_PROVIDER` selects the configured main provider.

### 4. The graph asks for missing details and resumes

If key details are missing or ambiguous, the graph reaches a clarification node and calls LangGraph `interrupt`. An interrupt means “save the current state and wait”; it does not discard the run. The API returns `status: needs_clarification`, a `thread_id`, and questions. The client posts the answer to the resume endpoint. LangGraph loads the checkpoint, supplies the answer, and routes back through the guardrail so the updated request is checked again. The graph allows up to three clarification rounds, then continues with the information it has and records that assumption.

### 5. Query length is estimated; compression is conditional

The backend builds a high-signal search query from the extracted role, seniority, and recognized skills. Location, country, and work mode stay as separate search filters. If the role is still unknown, the natural-language request is retained. The backend estimates tokens with the `cl100k_base` tokenizer; if that tokenizer is unavailable, it estimates from character length. This is a budget estimate, not the provider’s billed-token count.

If the estimate is at or below `MAX_QUERY_TOKENS` (default `1200`), the compressor is skipped. Only when the estimate exceeds the limit does the graph call the guardrail/small model to shorten the query while preserving its role and important constraints. The API reports the estimate and whether it compressed the query.

### 6. The user reviews the search plan before any source call

The graph creates a typed `SearchPlan` showing the query, role, geography, seniority, work mode, currency, extra details, selected sources, source-scope warnings, and sparse-result broadening settings. It interrupts again with `status: needs_approval`. No job provider has been called at this point.

The user can resume with `{"decision":"approve"}` or `{"decision":"edit", ...}`. An edit is treated as approval of the edited plan: the backend validates the edit and continues through the guardrail before calling sources; it does not ask for a second approval. This pause lets the user catch a bad location, title, or source choice before external APIs are queried.

### 7. Job tools retrieve, normalize, cache, and filter postings

After approval, LangGraph’s `ToolNode` runs the enabled source tools. When both sources are eligible, the tool calls can run independently. Adzuna needs its app ID and key. Himalayas is enabled by default but can be disabled in the request; it is excluded for on-site searches and needs a country code for a location-specific search so worldwide results are not mixed into a local market. Its results are country-wide rather than city-specific; for local or hybrid searches they are labeled supplemental and excluded from local market metrics.

`app/providers.py` converts both APIs’ different response formats into one `Posting` schema: a stable ID, source, title, employer, location, description, salary values/currency/pay period, posted date, job link, and available skill labels. Expired Himalayas posts are dropped. The workflow removes duplicate IDs, filters off-role results, respects `MAX_POSTINGS`, and keeps source errors. Adzuna and Himalayas data can be incomplete: salary periods, posting dates, or other fields may not be supplied.

`app/cache.py` caches provider responses in a SQLite table. Its key is a hash of the source name and canonicalized search parameters, so the same source and same parameters can reuse a result. Each entry expires after `CONTENT_CACHE_TTL_SECONDS` (default 1800 seconds / 30 minutes); expired entries are discarded on lookup. The cache stores job-source responses, not LLM answers. Checkpoints, preferences, and this cache use the same configured SQLite database file.

The cache key does not include the user ID: equivalent searches can reuse source data across users, while saved preferences remain namespaced per user. This avoids repeating identical provider calls during the cache lifetime.

Provider HTTP requests have a timeout and retry up to three attempts for rate limits, server errors, and network failures. Errors are returned as source notes so the report can indicate partial coverage. One source can still provide usable results if the other fails. If a source failed, the graph avoids treating the low count as a reason to broaden that search. A source-level failure may produce a partial completed report; an unhandled request/model failure is returned as an HTTP 502 with a sanitized detail message.

The API also uses a small in-process lock per `thread_id` to prevent simultaneous graph mutations for the same thread. Different threads can still run concurrently. This lock is local to one API process, not a distributed lock shared by multiple server instances. `CORS_ORIGINS` controls which browser origins may call the API; CORS is a browser rule, not user authentication.

### 8. Sparse results are broadened, then postings are analyzed

When sources succeed but the number of relevant postings is below `MIN_POSTINGS_FOR_BRIEF` (default `20`), the graph can retry with detail/skill terms removed and then the role alone. The default permits up to two broader attempts after the initial search. This bounded retry avoids an open-ended search and does not use broadening to hide provider errors.

Relevant postings are sent to parallel analysis batches (`ANALYSIS_BATCH_SIZE`, default `100`). The main LLM summarizes batch evidence into a Pydantic `BatchAnalysis`. The backend validates the result and removes evidence IDs that are not in that batch. Skill names are normalized (for example, spelling variants are merged), and counts are recomputed from distinct source postings rather than accepted solely from the model.

### 9. The final report combines computed metrics and model analysis

The backend combines batch findings with validated posting data. It calculates the number of relevant postings and employers, newest posting date and postings from the last 30 days, salary statistics and pay-disclosure share, and skill counts by distinct posting. A salary midpoint is the average of the supplied minimum and maximum (or the one available value); salary groups stay separate by currency and pay period. It attaches valid source posting IDs to findings so the API can return evidence links. The final `MarketBrief` contains a 2–3 sentence summary, demand/compensation/skills insights, recommendations, one hiring outlook when evidence is sufficient, assumptions, source notes, and run notes with questions, answers, and postings analyzed. It is returned as JSON and rendered as Markdown.

Confidence labels are tied to sample sizes and coverage rules recorded in the assumptions. If fewer than 10 relevant postings are available, all insight confidence labels are lowered to Low. Hiring outlook is directional: postings show employer activity, not candidate supply or time-to-hire. With insufficient evidence it is reported as unassessed rather than inferred from an empty result set.

The implemented confidence rules are: **demand** is High at 50 or more postings, Medium at 20–49, and Low below 20; **salary** is High at 50 or more pay disclosures with at least 60% coverage, Medium at 10 or more with at least 20% coverage, and Low otherwise; **skills** are High with at least 50 total postings and 20 mentions of the top skill, Medium with at least 20 postings and 5 top-skill mentions, and Low otherwise. Any insight is lowered to Low when fewer than 10 relevant postings exist. Skill variants such as “Postgres” and “PostgreSQL” are merged and each posting counts once per skill. The report groups salary by currency and pay period; it does not label an unknown pay period as annual.

Hiring outlook has one of three labels—Favourable, Competitive, or Hard to fill—when the evidence supports a directional label. If the model leaves it blank, the code uses Competitive only when there are at least `MIN_POSTINGS_FOR_BRIEF` postings and 10 employers; otherwise it is “Not assessed.” The reason states that this is directional: job ads show employer activity, not candidate supply or actual time to hire.

## Runtime settings and credentials

Settings come from environment variables (a local `.env` file during development, or the hosting provider’s environment settings after deployment). The repository has an `.env.example`; real keys belong only in the private environment, never in source control.

| Setting | Default or purpose |
| --- | --- |
| `LLM_PROVIDER` | Defaults to `nvidia`; selects the main model provider. Code also supports Gemini and OpenRouter. |
| `NVIDIA_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY` | Credentials for the selected main model provider. Only the provider selected by `LLM_PROVIDER` is used for main analysis. |
| `NVIDIA_MAIN_MODEL`, `GEMINI_MAIN_MODEL`, `OPENROUTER_MAIN_MODEL` | Main analysis model choices for the corresponding provider; the NVIDIA default is `thinkingmachines/inkling-2-mini`. |
| `GROQ_API_KEY`, `GROQ_GUARDRAIL_MODEL` | When configured, Groq is used for guardrail and compression; the default model is `openai/gpt-oss-120b`. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Both are required to search Adzuna. |
| `ADZUNA_COUNTRY` | `in`; fallback Adzuna country when the request has no country code. |
| `HIMALAYAS_API_KEY` | Optional API credential for Himalayas. Himalayas can be disabled in the request. |
| `CORS_ORIGINS` | Comma-separated browser origins allowed to make cross-origin API requests. |
| `DATABASE_PATH` | `data/market_scout.sqlite3`; stores graph checkpoints, preferences, and provider cache. |
| `MAX_QUERY_TOKENS` | `1200`; query estimate above this triggers compression. |
| `CONTENT_CACHE_TTL_SECONDS` | `1800`; cache entry lifetime, in seconds. Set to `0` to disable cache writes. |
| `MAX_POSTINGS` | `250`; upper bound on combined postings kept for a run. |
| `MIN_POSTINGS_FOR_BRIEF` | `20`; below this, a successful source search may be broadened. |
| `ANALYSIS_BATCH_SIZE` | `100`; maximum postings sent to one analysis batch. |
| `ADZUNA_RESULTS_PER_PAGE` | `50`; results requested per Adzuna page. |
| `REQUEST_TIMEOUT_SECONDS` | `15`; timeout for provider and model requests. |

Provider credentials and models are selected in `app/config.py`; request and response limits are validated there. Deployment storage matters: on Render Free, the SQLite file is on an ephemeral filesystem and may be lost when the service restarts or spins down.

## Backend files and their jobs

| File | What it does |
| --- | --- |
| `app/main.py` | FastAPI routes, request/resume handling, thread ownership checks, SQLite initialization, and JSON/Markdown response assembly. |
| `app/graph.py` | Graph state, prompt and decision nodes, interrupts, routes, source dispatch, broadening, analysis, and brief creation. |
| `app/providers.py` | Adzuna and Himalayas HTTP calls, retry behavior, provider eligibility, normalization, and result merging. |
| `app/cache.py` | SQLite TTL cache for provider responses. |
| `app/schemas.py` | Pydantic types for requests, plans, postings, analyses, briefs, run notes, and responses. |
| `app/llm.py` | Main and guardrail model selection, structured-output parsing, validation, repair, and supported fallback handling. |
| `app/config.py` | Environment variables, provider selection, credentials, token limit, batch sizes, timeouts, and data limits. |

## Failure modes and limits

Job APIs can time out, rate-limit, return no matching jobs, or fail independently. Adzuna can return a location error; a successful HTTP response can still contain zero results. Himalayas cannot support city-level demand. Missing pay periods make salary comparisons less certain. A model may misclassify a role or seniority, miss skills, or fail structured validation; one repair attempt lowers but does not remove that risk. A source outage or sparse results can make the brief incomplete. Counts describe returned postings, not the whole labor market. The cache can be up to its TTL old. On Render Free, SQLite data can disappear when the ephemeral service filesystem restarts.
