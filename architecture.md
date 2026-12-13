# Talent Market Scout Backend Architecture

This write-up maps the assessment’s backend requirements to the implemented FastAPI and LangGraph agent. The workflow uses typed state, explicit routing, human approval before source calls, and evidence-backed output.

## Architecture

```mermaid
flowchart LR
    A[FastAPI start / resume / status] --> B[Guardrail on every turn]
    B -->|Ambiguous| C[Clarification interrupt]
    C -->|Resume with answer| B
    B -->|Clear request| D[Estimate query tokens]
    D -->|Over limit only| E[Compress query]
    D -->|Within limit| F[Prepare search plan]
    E --> F
    F --> G[Search-plan approval interrupt]
    G -->|Resume approve or edit| B
    B -->|Approved plan| H[Adzuna and Himalayas tools]
    H --> I[Normalize, merge, and filter postings]
    I -->|Sparse results and healthy sources| J[Broaden within attempt cap]
    J --> H
    I --> K[Parallel analysis batches]
    K --> L[Validated JSON and Markdown brief]
```

`app/graph.py` defines `ScoutState` and the `StateGraph`; `app/main.py` validates API requests and manages start, resume, and status routes. The typed state carries request details, clarification history, plan approval, source results, errors, analyses, and the final brief. A `thread_id` ties these values to a LangGraph SQLite checkpoint, allowing the graph to resume after an interrupt. Explicit nodes make routing and pause points reviewable; append reducers collect parallel batch results before the final brief is written.

## Assessment requirements and implementation

- **Typed LangGraph StateGraph:** Implemented with `ScoutState` (`TypedDict`) and Pydantic request, plan, posting, analysis, and response schemas.
- **Human-in-the-loop:** The agent pauses with targeted clarification questions when needed, then pauses again for search-plan approval. The resume endpoint supplies answers or an approve/edit decision; sources are not queried before approval.
- **Checkpointing and memory:** `SqliteSaver` preserves interrupted runs. LangGraph `SqliteStore` saves user preferences across runs, keyed by `X-User-ID`.
- **Job-source tools and sparse results:** Adzuna and Himalayas are LangChain tools run through LangGraph `ToolNode`. Results are normalized, deduplicated, and role/location filtered. When sources succeed but relevant results are sparse, the graph broadens the query within a bounded attempt count.
- **Analysis and structured output:** LangGraph `Send` fans postings into parallel batches. Pydantic-validated results produce JSON and Markdown with demand, compensation, skills, evidence, confidence, hiring outlook, recommendations, clarifications, and assumptions.

## Additional backend controls

- **Per-turn guardrail:** Checks every incoming user turn for safety, completeness, and extracted search fields. Configured Groq is used for this check; the selected small model is the fallback when Groq is absent.
- **Conditional query compression:** Token estimation runs before planning. The query compressor is called only when the estimate exceeds `MAX_QUERY_TOKENS`; configured Groq handles compression.
- **Content cache:** `app/cache.py` stores provider responses in SQLite with a configurable TTL, reducing repeated API calls for equivalent searches.
- **Model output recovery:** Structured output is schema-validated and gets one repair attempt; provider/model failures are recorded as errors rather than silently presented as complete evidence.

## Known failure modes

Job APIs can time out, rate-limit, return empty or stale results, or fail independently. Adzuna may omit salary periods; Himalayas is remote-only and country-scoped, so it cannot establish city-level demand. LLMs can misclassify role or seniority, miss skills, or fail validation despite a repair attempt. Counts describe returned postings, not the entire labor market; incomplete source coverage is reported rather than treated as a reliable market count. SQLite data on Render Free can be lost when its ephemeral filesystem restarts.
