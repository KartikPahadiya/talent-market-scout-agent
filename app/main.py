import threading
import re
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import Annotated, Any, Iterator
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from app.cache import ContentCache
from app.config import get_settings
from app.graph import build_graph, make_initial_state, resume_command
from app.providers import JobProviders
from app.schemas import Posting, PostingEvidence, ResumeRequest, ScoutRequest, ScoutResponse


class ThreadLockRegistry:
    """Serialize changes to one thread without blocking unrelated scout runs."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[str, tuple[Any, int]] = {}

    @contextmanager
    def hold(self, thread_id: str) -> Iterator[None]:
        with self._guard:
            lock, users = self._entries.get(thread_id, (threading.Lock(), 0))
            self._entries[thread_id] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._guard:
                _, users = self._entries[thread_id]
                if users == 1:
                    del self._entries[thread_id]
                else:
                    self._entries[thread_id] = (lock, users - 1)


UserId = Annotated[
    str,
    Header(
        alias="X-User-ID",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._:@-]+$",
    ),
]


def _thread_snapshot(thread_id: str, user_id: str) -> Any:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = app.state.graph.get_state(config)
    if (
        not snapshot.values
        or snapshot.values.get("user_id", "local-demo-user") != user_id
    ):
        raise HTTPException(status_code=404, detail="Unknown market-scout thread.")
    return snapshot


def _safe_provider_error(exc: Exception, settings: Any) -> str:
    """Expose useful provider status details while stripping credentials and URLs."""
    if type(exc).__name__ == "GoogleRateLimitError":
        return (
            "GoogleRateLimitError: Gemini rate or quota limit reached. Check the active RPM, TPM, "
            "and RPD limits for this project in Google AI Studio, then retry after the limit resets."
        )

    if hasattr(exc, "errors") and callable(exc.errors):
        try:
            issues = exc.errors(include_input=False, include_context=False)
        except TypeError:
            issues = exc.errors()
        safe_issues = []
        for issue in issues[:4]:
            location = ".".join(str(part) for part in issue.get("loc", ())) or "response"
            message = str(issue.get("msg", "invalid value"))
            safe_issues.append(f"{location}: {message}")
        schema = getattr(exc, "title", "response schema")
        if safe_issues:
            return f"{schema} validation failed: " + "; ".join(safe_issues)

    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    code = None
    message = None
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            code = error.get("code") or error.get("type")
            message = error.get("message")
    if not message and status is None:
        if isinstance(exc, ValueError):
            detail = re.sub(r"https?://\S+", "[provider URL]", str(exc))
            for name in ("openrouter_api_key", "nvidia_api_key", "gemini_api_key", "groq_api_key", "adzuna_app_id", "adzuna_app_key", "himalayas_api_key"):
                secret = getattr(settings, name, None)
                if secret:
                    value = secret.get_secret_value()
                    if value:
                        detail = detail.replace(value, "[redacted]")
            return f"{type(exc).__name__}: {detail[:240]}"
        return type(exc).__name__

    detail = str(message or "provider returned an error")
    detail = re.sub(r"https?://\S+", "[provider URL]", detail)
    for name in ("openrouter_api_key", "nvidia_api_key", "gemini_api_key", "groq_api_key", "adzuna_app_id", "adzuna_app_key", "himalayas_api_key"):
        secret = getattr(settings, name, None)
        if secret:
            value = secret.get_secret_value()
            if value:
                detail = detail.replace(value, "[redacted]")
    detail = detail[:240]
    parts = [type(exc).__name__]
    if status is not None:
        parts.append(f"HTTP {status}")
    if code:
        parts.append(str(code)[:80])
    parts.append(detail)
    return ": ".join(parts[:2]) + (f" ({', '.join(parts[2:])})" if len(parts) > 2 else "")


def _snapshot_response(
    thread_id: str,
    snapshot: Any,
    result: dict[str, Any] | None = None,
    query_token_limit: int = 1200,
) -> ScoutResponse:
    values = dict(snapshot.values or {})
    pending = bool(snapshot.next)
    status = values.get("status", "needs_clarification") if pending else values.get("status", "completed")
    if pending and status not in {"needs_clarification", "needs_approval"}:
        status = "needs_clarification"
    interrupts = (result or {}).get("__interrupt__", [])
    questions = values.get("questions", [])
    if interrupts:
        first = interrupts[0]
        details = getattr(first, "value", None)
        if isinstance(details, dict):
            questions = details.get("questions", questions)

    brief = values.get("brief")
    if brief:
        brief = dict(brief)
        run_notes = dict(brief.get("run_notes") or {})
        run_notes.update({
            "token_estimate": values.get("token_estimate", 0),
            "query_token_estimate_before": values.get("query_token_estimate_before", values.get("token_estimate", 0)),
            "query_token_limit": query_token_limit,
            "query_compressed": values.get("query_compressed", False),
        })
        brief["run_notes"] = run_notes
    raw_postings = values.get("postings", [])
    postings = [Posting.model_validate(item) for item in raw_postings]
    evidence_sources = [
        PostingEvidence(
            posting_id=posting.posting_id,
            source=posting.source,
            title=posting.title,
            company=posting.company,
            location=posting.location,
            salary_min=posting.salary_min,
            salary_max=posting.salary_max,
            salary_currency=posting.salary_currency,
            salary_period=posting.salary_period,
            url=posting.url,
        )
        for posting in postings
    ]
    markdown = _brief_markdown(brief, evidence_sources, values.get("postings_analyzed", 0)) if brief and status == "completed" else None
    response = ScoutResponse(
        thread_id=thread_id,
        status=status,
        questions=questions if status == "needs_clarification" else [],
        search_plan=values.get("search_plan") if status == "needs_approval" else None,
        remembered_preferences=values.get("remembered_preferences", {}),
        brief=brief if status == "completed" else None,
        markdown=markdown,
        evidence_sources=evidence_sources if status == "completed" else [],
        postings_analyzed=values.get("postings_analyzed", 0),
        sources=values.get("sources", []),
        token_estimate=values.get("token_estimate", 0),
        query_compressed=values.get("query_compressed", False),
    )
    if status == "blocked":
        response.error = values.get("guardrail_reason") or (brief or {}).get("summary", "Request blocked by guardrail.")
    return response


def _brief_markdown(brief: dict[str, Any], sources: list[PostingEvidence], postings_analyzed: int = 0) -> str:
    links = {item.posting_id: item for item in sources}
    run_notes = brief.get("run_notes") or {}
    lines = ["# Talent Market Scout Brief", "", str(brief.get("summary", "")), "", "## Market findings"]
    for insight in brief.get("insights", []):
        dimension = str(insight.get("dimension", "")).replace("_", " ").title()
        confidence = insight.get("confidence", "Low")
        lines.extend([f"", f"### {dimension} · {confidence}", str(insight.get("finding", ""))])
        cited = []
        seen_labels: set[str] = set()
        for posting_id in insight.get("evidence_posting_ids", []):
            item = links.get(posting_id)
            if item:
                label = item.title.strip() or "Job posting"
                employer = (item.company or "").strip()
                if employer:
                    label = f"{label} — {employer}"
                elif item.source:
                    label = f"{label} — {item.source}"
                if label in seen_labels:
                    label = f"{label} (posting {item.posting_id})"
                seen_labels.add(label)
                safe_label = label.replace("[", "(").replace("]", ")")
                cited.append(f"[{safe_label}]({item.url})" if item.url else safe_label)
        if cited:
            lines.extend(["", f"**Evidence · {len(cited)} postings**", *(f"- {item}" for item in cited)])
        else:
            lines.append("Evidence: no matching posting links were available.")
    outlook = brief.get("hiring_outlook") or "Not assessed"
    lines.extend(["", "## Hiring outlook", f"**{outlook}**", "", str(brief.get("hiring_outlook_reason", ""))])
    recommendations = brief.get("recommendations", [])
    if recommendations:
        lines.extend(["", "## Recommendations"])
        lines.extend(f"- {item}" for item in recommendations)
    note_posting_count = run_notes.get("postings_analyzed", postings_analyzed)
    token_estimate = run_notes.get("token_estimate", 0)
    token_estimate_before = run_notes.get("query_token_estimate_before", token_estimate)
    query_token_limit = run_notes.get("query_token_limit", 1200)
    query_compressed = run_notes.get("query_compressed", False)
    if query_compressed:
        compression_note = (
            f"Applied after exceeding the {query_token_limit}-token limit "
            f"({token_estimate_before} → {token_estimate} estimated tokens)."
        )
    else:
        compression_note = f"Not needed ({token_estimate} estimated tokens; limit {query_token_limit})."
    lines.extend([
        "", "## Run notes",
        f"- Relevant postings analyzed: {note_posting_count}.",
        f"- Query compression: {compression_note}",
    ])
    questions = run_notes.get("clarification_questions", brief.get("clarification_questions", []))
    answers = run_notes.get("clarification_answers", brief.get("clarification_answers", []))
    if questions:
        for index, question in enumerate(questions):
            answer = answers[index] if index < len(answers) else "(no answer recorded)"
            lines.append(f"- **Question:** {question}  \n  **Answer:** {answer}")
    else:
        lines.append("- No clarification was needed.")
    assumptions = run_notes.get("assumptions", brief.get("assumptions", []))
    if assumptions:
        lines.extend(["", "## Assumptions"])
        lines.extend(f"- {item}" for item in assumptions)
    notes = brief.get("source_notes", [])
    if notes:
        lines.extend(["", "## Sources and scope"])
        lines.extend(f"- {item}" for item in notes)
    if any(item.source == "Himalayas" for item in sources):
        lines.append("- Himalayas job links and API data are provided under the [Himalayas API terms](https://himalayas.app/docs/remote-jobs-api).")
    return "\n".join(lines).strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        checkpointer = stack.enter_context(SqliteSaver.from_conn_string(str(settings.database_path)))
        checkpointer.setup()
        store = stack.enter_context(SqliteStore.from_conn_string(str(settings.database_path)))
        store.setup()
        cache = ContentCache(settings.database_path, settings.content_cache_ttl_seconds)
        providers = JobProviders(settings, cache)
        app.state.settings = settings
        app.state.graph = build_graph(settings, checkpointer, providers, store)
        app.state.thread_locks = ThreadLockRegistry()
        yield


app = FastAPI(
    title="Joveo Talent Market Scout API",
    version="0.1.0",
    description="Human-in-the-loop job-market research using LangGraph, Adzuna, and Himalayas.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in get_settings().cors_origins.split(",") if origin.strip()],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-User-ID"],
)


@app.get("/healthz", tags=["operations"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/market-scout", response_model=ScoutResponse, tags=["market scout"])
def start_market_scout(payload: ScoutRequest, user_id: UserId = "local-demo-user") -> ScoutResponse:
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    try:
        with app.state.thread_locks.hold(thread_id):
            initial_state = make_initial_state(payload, user_id)
            result = app.state.graph.invoke(initial_state, config=config)
            snapshot = app.state.graph.get_state(config)
        return _snapshot_response(thread_id, snapshot, result, app.state.settings.max_query_tokens)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Market scout run failed: {_safe_provider_error(exc, app.state.settings)}",
        ) from exc


@app.post(
    "/api/v1/market-scout/{thread_id}/resume",
    response_model=ScoutResponse,
    tags=["market scout"],
)
def resume_market_scout(
    thread_id: str,
    payload: ResumeRequest,
    user_id: UserId = "local-demo-user",
) -> ScoutResponse:
    config = {"configurable": {"thread_id": thread_id}}
    try:
        with app.state.thread_locks.hold(thread_id):
            snapshot = _thread_snapshot(thread_id, user_id)
            if not snapshot.next:
                raise HTTPException(status_code=409, detail="This market-scout thread is not waiting for input.")
            pending_status = snapshot.values.get("status")
            if pending_status == "needs_approval":
                if payload.decision is None:
                    raise HTTPException(status_code=422, detail="This thread needs a plan decision: approve or edit.")
                resume_value = {
                    "decision": payload.decision,
                    "edited_query": payload.edited_query,
                    "edited_plan": payload.edited_plan.model_dump(mode="json", exclude_unset=True) if payload.edited_plan else None,
                }
            else:
                if payload.answers is None:
                    raise HTTPException(status_code=422, detail="This thread needs clarification answers.")
                resume_value = payload.answers
            result = app.state.graph.invoke(resume_command(resume_value), config=config)
            updated = app.state.graph.get_state(config)
        return _snapshot_response(thread_id, updated, result, app.state.settings.max_query_tokens)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Market scout resume failed: {_safe_provider_error(exc, app.state.settings)}",
        ) from exc


@app.get("/api/v1/market-scout/{thread_id}", response_model=ScoutResponse, tags=["market scout"])
def get_market_scout(thread_id: str, user_id: UserId = "local-demo-user") -> ScoutResponse:
    snapshot = _thread_snapshot(thread_id, user_id)
    return _snapshot_response(thread_id, snapshot, query_token_limit=app.state.settings.max_query_tokens)

