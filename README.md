# Talent Market Scout Agent

FastAPI backend for the Joveo Talent Market Scout assessment. It uses a typed LangGraph workflow with SQLite checkpointing, human clarification, LangChain tools executed through a LangGraph `ToolNode` for Adzuna and Himalayas, cached source results, and configurable Gemini, OpenRouter, or NVIDIA NIM chat models.

## Setup

Python 3.11 or newer is required.

```powershell
uv sync
Copy-Item .env.example .env
```

Add your provider credentials to `.env`. Keep the file private and do not commit it.

```dotenv
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_key
OPENROUTER_MAIN_MODEL=openrouter/free
OPENROUTER_SMALL_MODEL=openrouter/free
OPENROUTER_STRUCTURED_FALLBACK_MODEL=scaledown/toolcall:free
GEMINI_API_KEY=your_gemini_key
GEMINI_MAIN_MODEL=gemini-3.8-flash
GEMINI_SMALL_MODEL=gemini-3.5-flash-lite
GROQ_API_KEY=your_groq_key
GROQ_GUARDRAIL_MODEL=openai/gpt-oss-120b

ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key
ADZUNA_COUNTRY=in
HIMALAYAS_API_KEY=your_himalayas_key
```

The recommended assessment setup is `LLM_PROVIDER=gemini` with your `GEMINI_API_KEY`. Gemini uses native JSON-schema structured output in LangChain. To use OpenRouter or NVIDIA NIM instead, set `LLM_PROVIDER=openrouter` or `LLM_PROVIDER=nvidia` and provide the corresponding key and model IDs. OpenRouter/NVIDIA use function-calling structured output; the backend never silently switches providers or to a paid model.

Start the API:

```powershell
uv run uvicorn app.main:app --reload
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`; health check: `http://127.0.0.1:8000/healthz`.

## React chat UI

The React UI lives in `frontend/`. Install Node.js 20.19 or newer, then run:

```powershell
cd frontend
npm install
npm run dev
```

Start the FastAPI server in another terminal with the command above. Vite proxies `/api` requests to `http://127.0.0.1:8000`; the UI is served at `http://127.0.0.1:5173`. The browser creates a stable local user ID for the API's `X-User-ID` header.

The interface supports the assessment flow: submit a request, answer clarification questions, review and edit the search plan, approve the search, and inspect evidence links in the final brief. UI direction is adapted from [Unslop](https://github.com/heydamir/unslop), licensed under CC BY 4.0.

## Deploy

### Backend on Render

Create a **Web Service** from this GitHub repository and use the repository root as the service root.

- Runtime: **Python 3**
- Build command: `pip install uv && uv sync --frozen --no-dev`
- Start command: `uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/healthz`

Set the provider and data-source credentials in Render's Environment settings (copy the applicable values from `.env.example`; never upload `.env`). Set `CORS_ORIGINS` to `http://localhost:5173,http://127.0.0.1:5173,https://YOUR-VERCEL-DOMAIN.vercel.app` after the frontend is deployed. Render Free services have an ephemeral filesystem, so the SQLite checkpoints, preferences, and cache can reset after a restart or spin-down. For persistent SQLite data, use a paid Render service with a persistent disk mounted at `/var/data`, then set `DATABASE_PATH=/var/data/market_scout.sqlite3`.

### Frontend on Vercel

Import the same GitHub repository as a Vercel project and set **Root Directory** to `frontend`.

- Framework preset: **Vite**
- Build command: `npm run build`
- Output directory: `dist`
- Environment variable: `VITE_API_BASE_URL=https://YOUR-RENDER-SERVICE.onrender.com`

Redeploy the Vercel project after adding the environment variable, then add its production `vercel.app` origin to Render's `CORS_ORIGINS` and redeploy the backend. Local development leaves `VITE_API_BASE_URL` empty and uses Vite's `/api` proxy.

Render Free web services can spin down when idle, so the first API request after inactivity may take longer while the service wakes. See [Render's FastAPI deployment guide](https://render.com/docs/deploy-fastapi), [Render filesystem limits](https://render.com/docs/free), and [Vercel's Vite guide](https://vercel.com/docs/frameworks/frontend/vite).

Example request bodies are in `samples/clear_request.json` and `samples/ambiguous_request.json`. Submit the ambiguous example, then post the response's `thread_id` and your answer to the resume endpoint.

## Endpoints

### Start a market search

`POST /api/v1/market-scout`

```json
{
  "role": "Data Analyst",
  "location": "Bengaluru",
  "country_code": "IN",
  "seniority": "Mid-level",
  "work_mode": "hybrid",
  "currency": "INR",
  "extra_details": "Focus on SQL, Python, and dashboarding",
  "include_himalayas": true
}
```

The response is `completed`, `needs_clarification`, `needs_approval`, or `blocked`. `needs_clarification` means the request is ambiguous or missing required details. `needs_approval` means the request is clear and the agent is waiting for approval of its proposed plan. Clarification and plan-review responses include a `thread_id`; a clarification contains up to three questions, while a plan-review response contains the proposed `search_plan`.

### Resume after clarification

`POST /api/v1/market-scout/{thread_id}/resume`

```json
{ "answers": "Mid-level product data analyst roles in Bengaluru, hybrid." }
```

When the request is clear, the API returns `status: "needs_approval"` with a `search_plan` before contacting job sources. Approve it with:

```json
{ "decision": "approve" }
```

Or revise its query, location, work mode, currency, or Himalayas source selection (`include_himalayas`) before approving it:

```json
{
  "decision": "edit",
  "edited_plan": {
    "query": "senior data analyst SQL Python",
    "location": "Bengaluru",
    "country_code": "IN",
    "work_mode": "hybrid",
    "currency": "INR",
    "include_himalayas": false
  }
}
```

The `query` is required in `edited_plan`; omitted scope fields keep their proposed values. Available sources are recalculated from the edited scope and server credentials.

`GET /api/v1/market-scout/{thread_id}` returns the saved run state and brief.

## Agent flow

```text
Intake -> guardrail (every user turn) -> clarify and resume when needed
       -> estimate query tokens -> compress only above MAX_QUERY_TOKENS
       -> plan -> user approval/edit -> Adzuna/Himalayas tools -> broaden up to twice if sparse
       -> parallel batch analysis with LangGraph `Send` -> structured brief
```

When `GROQ_API_KEY` is set, Groq's configured GPT-OSS model handles both guardrail checks and conditional query compression. The guardrail runs on every initial request and clarification answer; compression runs only when the estimated context exceeds `MAX_QUERY_TOKENS` (default 1,200). Groq uses JSON-schema structured output. If no Groq key is set, the selected provider's small model handles both jobs. Deterministic clarification checks run alongside the guardrail, including the assessment's ambiguous bare `Engineer` and `Texas` example. The token estimate uses `tiktoken`'s `cl100k_base` encoding and falls back to a character estimate if encoding is unavailable.

Job results are cached in SQLite for `CONTENT_CACHE_TTL_SECONDS` (default 1,800 seconds); cache hits remain available for reuse until expiry, and a value of `0` disables caching. LangGraph checkpoints, its persistent `SqliteStore`, and cached content share `DATABASE_PATH`. The optional `X-User-ID` header separates saved preferences and checks thread ownership; it defaults to `local-demo-user` for the single-user assessment demo. When using a custom ID, send the same header on start, resume, and GET requests. This client-supplied ID is not authentication, so add real authentication before exposing the API publicly. Preferences remember explicitly supplied currency and work mode across runs and only fill them when later requests omit those fields. Adzuna results use the configured country code. Himalayas is enabled for all non-onsite searches as a remote-only supplemental source; for hybrid requests it is disclosed as remote evidence, not hybrid openings. Its geography is country-level when a country code is supplied, otherwise worldwide. Returned postings are filtered by requested role before counts and analysis. Provider credentials are only read server-side.

Job-source calls are defined as typed LangChain tools and executed in parallel by LangGraph's `ToolNode`; source results are normalized and merged in a dedicated graph node. Analysis batches fan out in parallel using LangGraph `Send` and merge via a reducer. LLM outputs are requested through LangChain structured output and validated as Pydantic models. Gemini uses native JSON-schema output. Malformed structured output gets one repair attempt; OpenRouter can also use the configured free constrained-tool fallback. Outputs are validated against Pydantic schemas; the workflow does not parse unconstrained free text. The brief includes evidence IDs and source notes. Demand and detected skill counts are computed from returned postings; salary statistics include median midpoint, the middle 50% range, and the share of postings disclosing salary, grouped by currency and stated pay period. Salary figures are never combined across different currencies or periods. Placeholder findings are removed, and small result sets are marked directional. Skill counts use a documented local alias list over descriptions and API skill tags, not job titles. The hiring outlook uses the assignment's three labels when assessable and is `null` when no postings or model failure leave insufficient evidence.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini`, `openrouter`, or `nvidia` | `openrouter` |
| `GEMINI_API_KEY` / `OPENROUTER_API_KEY` / `NVIDIA_API_KEY` | Selected provider credential | unset |
| `OPENROUTER_MAIN_MODEL` | Main analysis model on OpenRouter | `openrouter/free` |
| `OPENROUTER_SMALL_MODEL` | Fallback guardrail and conditional compressor if Groq key is unset | `openrouter/free` |
| `OPENROUTER_STRUCTURED_FALLBACK_MODEL` | Free structured tool-call retry when the selected OpenRouter model omits a call | `scaledown/toolcall:free` |
| `NVIDIA_MAIN_MODEL` | Main analysis model on NVIDIA NIM | `meta/llama-3.1-8b-instruct` |
| `NVIDIA_SMALL_MODEL` | Fallback guardrail and conditional compressor if Groq key is unset | `meta/llama-3.1-8b-instruct` |
| `GEMINI_MAIN_MODEL` | Main analysis model on Gemini | `gemini-3.8-flash` |
| `GEMINI_SMALL_MODEL` | Fallback guardrail and conditional compressor if Groq key is unset | `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Groq key for guardrails and conditional query compression | unset |
| `GROQ_GUARDRAIL_MODEL` | Groq model used for both small-model tasks | `openai/gpt-oss-120b` |
| `ADZUNA_APP_ID` / `ADZUNA_APP_KEY` | Adzuna API credentials | unset |
| `ADZUNA_COUNTRY` | Default Adzuna country code | `in` |
| `HIMALAYAS_API_KEY` | Optional key for higher Himalayas limits | unset |
| `DATABASE_PATH` | Checkpoint and cache database | `data/market_scout.sqlite3` |
| `MAX_QUERY_TOKENS` | Query compression trigger | `1200` |
| `CONTENT_CACHE_TTL_SECONDS` | Provider-result TTL | `1800` |
| `MAX_POSTINGS` | Maximum combined postings per run | `250` |
| `MIN_POSTINGS_FOR_BRIEF` | Result count that triggers broadening | `20` |
| `ANALYSIS_BATCH_SIZE` | Postings per main-model analysis call | `100` |
| `ADZUNA_RESULTS_PER_PAGE` | Adzuna page size | `50` |
| `REQUEST_TIMEOUT_SECONDS` | Outbound HTTP and LLM timeout | `15` |

## Data-source notes

- Adzuna's free API is intended for evaluation and permits personal or academic research; commercial analysis requires written agreement. Check the [current API terms](https://developer.adzuna.com/docs/terms_of_service) before deploying beyond this assessment.
- Himalayas covers remote jobs. Keep its API key server-side, cache results, attribute Himalayas in any user-facing brief, and remove expired listings. The backend drops records whose `expiryDate` has passed and sets result-cache TTL separately. For location-specific requests, it queries Himalayas only when a country code is known (unless the request is explicitly remote), to avoid mixing worldwide results into a city market. See the [Himalayas API docs and terms](https://github.com/Himalayas-App/remote-jobs-api).
- No job-board scraping is used. Jooble is not included in this first implementation.

## Limitations

- The free model catalog, quotas, and availability can change. Pin model IDs in `.env` when you need repeatable behavior. Free-tier rate limits may interrupt a run.
- SQLite is suitable for the local assessment demo; a multi-instance deployment should move checkpointing and cache storage to shared production stores.
- The brief describes observed API postings and is not a complete labor-market census. Salary coverage varies by source and role.

