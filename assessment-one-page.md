# Talent Market Scout Agent

## Backend architecture and assessment summary

### Architecture

The backend exposes FastAPI endpoints to start, resume, and inspect a run. The start endpoint launches a typed LangGraph `StateGraph`; its shared `ScoutState` keeps the request, clarification history, search plan and approval, source results and errors, batch analyses, and final brief together under a `thread_id`. I used explicit nodes and conditional edges so the workflow can pause safely, resume from a checkpoint, and route sparse or failed searches differently. `SqliteSaver` checkpoints runs, while LangGraph `SqliteStore` remembers explicit currency and work-mode preferences by `X-User-ID`.

The graph checks every user turn with a guardrail, asks for clarification when needed, estimates query tokens, and compresses only when the configured limit is exceeded. It presents a search plan before any source call. After approval, LangChain tools fetch Adzuna and Himalayas postings; the backend normalizes and filters them, broadens a sparse search up to twice when sources are healthy, and uses LangGraph `Send` to analyze 100-posting batches in parallel (up to 250 postings). Pydantic validates the JSON brief; the API also returns readable Markdown, evidence links, confidence tags, hiring outlook, recommendations, and run notes. A SQLite TTL cache reuses identical provider searches for 30 minutes. Himalayas is remote-only and country-scoped, so its results are kept out of local-city metrics.

### Human in the loop

LangGraph `interrupt` creates two pauses: one for missing or ambiguous request details and one for search-plan approval. The API returns a `thread_id`; the resume endpoint continues that saved checkpoint with the user’s answer or plan decision. Approval is required before job sources are queried. Editing a plan normally approves the edited version; if its query needs compression, the refreshed plan pauses for review again. The frontend reuses a browser-stored `X-User-ID`; Swagger callers must send the same header across runs to reuse preferences. This identifier groups state but is not authentication.

### Failure modes

Job sources can time out, rate-limit, return empty or stale results, or fail independently. Adzuna may omit salary periods; Himalayas cannot establish city-level demand. LLMs can misread role or seniority, miss skills, or return invalid structured data; schema validation and one repair attempt reduce but do not eliminate these errors. Findings describe returned postings, not the whole labor market, and low or incomplete samples produce directional or unassessed conclusions. The cache can serve data until its TTL expires. SQLite data on Render Free can disappear when its ephemeral filesystem restarts.

### What’s next

With more time, I would add authenticated user identity and durable hosted storage, then build an evaluation set for clarification quality, role matching, off-role filtering, evidence links, confidence labels, and report accuracy. Provider-health metrics and bounded retry/backoff policies would make partial failures easier to detect and explain.
