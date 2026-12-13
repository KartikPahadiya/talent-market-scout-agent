import { useEffect, useRef, useState } from "react";

const USER_ID_KEY = "joveo-market-scout-user-id";
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

function userId() {
  let id = window.localStorage.getItem(USER_ID_KEY);
  if (!id) {
    id = window.crypto?.randomUUID?.() ?? `scout-${Date.now()}`;
    window.localStorage.setItem(USER_ID_KEY, id);
  }
  return id;
}

async function api(path, body) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: body ? "POST" : "GET",
    headers: {
      "X-User-ID": userId(),
      ...(body ? { "Content-Type": "application/json" } : {}),
    },
    ...(body ? { body: JSON.stringify(body) } : {}),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status})`);
  }
  return data;
}

function ArrowUp() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M10 15V5M5.5 9.5 10 5l4.5 4.5" />
    </svg>
  );
}

function SandTrail() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

    const context = canvas.getContext("2d");
    let particles = [];
    const pointer = { x: 0, y: 0, active: false, lastMove: 0 };
    let frame = 0;
    let width = 0;
    let height = 0;
    let pixelRatio = 1;

    function resize() {
      pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      const count = Math.min(520, Math.max(180, Math.round((width * height) / 2300)));
      particles = Array.from({ length: count }, () => {
        const x = Math.random() * width;
        const y = Math.random() * height;
        return {
          x,
          y,
          homeX: x,
          homeY: y,
          vx: 0,
          vy: 0,
          size: 0.65 + Math.random() * 1.25,
          phase: Math.random() * Math.PI * 2,
        };
      });
      draw(performance.now(), false);
    }

    function draw(now, movingMagnet) {
      context.clearRect(0, 0, width, height);
      let stillSettling = false;
      const radius = Math.min(180, Math.max(130, width * 0.23));
      const magnetIsMoving = movingMagnet && pointer.active && now - pointer.lastMove < 150;

      for (const particle of particles) {
        const dx = pointer.x - particle.homeX;
        const dy = pointer.y - particle.homeY;
        const distance = Math.hypot(dx, dy) || 1;
        const influence = magnetIsMoving ? Math.max(0, 1 - distance / radius) ** 2 : 0;
        const bend = influence * 17 * Math.sin(Math.atan2(dy, dx) * 2);
        const targetX = particle.homeX + dx * influence * 0.24 - (dy / distance) * bend;
        const targetY = particle.homeY + dy * influence * 0.24 + (dx / distance) * bend;
        particle.vx = (particle.vx + (targetX - particle.x) * 0.095) * 0.84;
        particle.vy = (particle.vy + (targetY - particle.y) * 0.095) * 0.84;
        particle.x += particle.vx;
        particle.y += particle.vy;

        if (Math.abs(particle.x - particle.homeX) + Math.abs(particle.y - particle.homeY) > 0.12) {
          stillSettling = true;
        }

        const angle = Math.atan2(dy, dx);
        const fieldAngle = angle + Math.PI / 2 + Math.sin(angle * 2) * 0.72;
        const pulse = 0.9 + Math.sin(now / 520 + particle.phase) * 0.08 * influence;
        const length = particle.size * pulse * (1 + influence * 1.1);
        const opacity = 0.13 + influence * 0.56;
        context.save();
        context.translate(particle.x, particle.y);
        context.rotate(fieldAngle);
        context.beginPath();
        context.ellipse(0, 0, length * 1.35, length * (0.36 + influence * 0.12), 0, 0, Math.PI * 2);
        context.fillStyle = `rgba(191, 70, 31, ${opacity})`;
        context.fill();
        context.restore();
      }

      return stillSettling;
    }

    function animate(now) {
      const movingMagnet = pointer.active && now - pointer.lastMove < 150;
      const stillSettling = draw(now, movingMagnet);
      if (movingMagnet || stillSettling) frame = window.requestAnimationFrame(animate);
      else {
        pointer.active = false;
        frame = 0;
      }
    }

    function onPointerMove(event) {
      pointer.x = event.clientX;
      pointer.y = event.clientY;
      pointer.active = true;
      pointer.lastMove = performance.now();
      if (!frame) frame = window.requestAnimationFrame(animate);
    }

    resize();
    window.addEventListener("resize", resize, { passive: true });
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", resize);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  return <canvas ref={canvasRef} className="sand-trail" aria-hidden="true" />;
}

function SourceLinks({ ids, evidence }) {
  const byId = new Map(evidence.map((item) => [item.posting_id, item]));
  const sources = ids.map((id) => byId.get(id)).filter((item) => item?.url);
  if (!sources.length) return null;

  return (
    <details className="evidence-details">
      <summary>{sources.length} source{sources.length === 1 ? "" : "s"}</summary>
      <ul>
        {sources.map((item) => (
          <li key={item.posting_id}>
            <a href={item.url} target="_blank" rel="noreferrer">
              {item.title}
            </a>
            <span>{[item.company, item.source].filter(Boolean).join(" · ")}</span>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Brief({ response }) {
  const brief = response.brief;
  if (!brief) return null;
  const sourceCounts = response.sources.join(" · ");

  return (
    <article className="brief">
      <p className="brief-summary">{brief.summary}</p>
      <p className="brief-meta">
        {response.postings_analyzed} postings · {sourceCounts || "Sources unavailable"}
      </p>

      <div className="findings">
        {brief.insights.map((insight) => (
          <section className="finding" key={insight.dimension}>
            <div className="finding-heading">
              <h3>{insight.dimension.replaceAll("_", " ")}</h3>
              <span>{insight.confidence} confidence</span>
            </div>
            <p>{insight.finding}</p>
            <SourceLinks ids={insight.evidence_posting_ids} evidence={response.evidence_sources} />
          </section>
        ))}
      </div>

      <section className="brief-section">
        <h3>Hiring outlook</h3>
        <p>
          <strong>{brief.hiring_outlook || "Not assessed"}</strong>
          {brief.hiring_outlook_reason ? ` — ${brief.hiring_outlook_reason}` : ""}
        </p>
      </section>

      {brief.recommendations.length > 0 && (
        <section className="brief-section">
          <h3>Recommendations</h3>
          <ul className="plain-list">
            {brief.recommendations.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}
          </ul>
        </section>
      )}

      {brief.assumptions.length > 0 && (
        <section className="brief-section muted-section">
          <h3>Assumptions</h3>
          <ul className="plain-list">
            {brief.assumptions.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}
          </ul>
        </section>
      )}

      <section className="brief-section muted-section">
        <h3>Sources and scope</h3>
        <ul className="plain-list">
          {brief.source_notes.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}
        </ul>
      </section>
    </article>
  );
}

function PlanCard({ plan, onApprove, onEdit, active, busy }) {
  const [editing, setEditing] = useState(false);
  const [query, setQuery] = useState(plan.query);

  return (
    <section className="plan-card" aria-label="Search plan awaiting approval">
      <div className="plan-topline">
        <span className="plan-marker" aria-hidden="true" />
        <h3>Proposed search</h3>
      </div>
      <p className="plan-query">{plan.query}</p>
      <dl className="plan-details">
        {plan.role && <div><dt>Role</dt><dd>{plan.role}</dd></div>}
        {plan.location && <div><dt>Location</dt><dd>{[plan.location, plan.country_code].filter(Boolean).join(", ")}</dd></div>}
        {plan.seniority && <div><dt>Level</dt><dd>{plan.seniority}</dd></div>}
        {plan.work_mode && <div><dt>Work mode</dt><dd>{plan.work_mode}</dd></div>}
        <div><dt>Sources</dt><dd>{plan.sources.join(" · ") || "None configured"}</dd></div>
      </dl>
      {plan.source_warnings.length > 0 && (
        <ul className="plan-warnings">
          {plan.source_warnings.map((warning) => <li key={warning}>{warning}</li>)}
        </ul>
      )}

      {editing && (
        <label className="edit-query">
          <span>Search query</span>
          <textarea value={query} onChange={(event) => setQuery(event.target.value)} rows={2} />
        </label>
      )}

      {active ? (
        <div className="plan-actions">
          {editing ? (
            <>
              <button className="button-primary" onClick={() => onEdit(query)} disabled={busy || !query.trim()}>
                Search with edit
              </button>
              <button className="button-quiet" onClick={() => setEditing(false)} disabled={busy}>Cancel</button>
            </>
          ) : (
            <>
              <button className="button-primary" onClick={onApprove} disabled={busy}>Approve and search</button>
              <button className="button-quiet" onClick={() => setEditing(true)} disabled={busy}>Edit query</button>
            </>
          )}
        </div>
      ) : (
        <p className="plan-complete">Plan approved</p>
      )}
    </section>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [pending, setPending] = useState(null);
  const [working, setWorking] = useState(false);
  const [workingLabel, setWorkingLabel] = useState("");
  const [error, setError] = useState("");
  const endRef = useRef(null);

  function addMessage(message) {
    setMessages((current) => [...current, { id: window.crypto?.randomUUID?.() ?? String(Date.now()), ...message }]);
    requestAnimationFrame(() => endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }));
  }

  async function showResponse(response) {
    if (response.status === "needs_clarification") {
      setPending({ kind: "clarification", threadId: response.thread_id });
      addMessage({ role: "assistant", kind: "clarification", questions: response.questions });
      return;
    }
    if (response.status === "needs_approval") {
      setPending({ kind: "approval", threadId: response.thread_id });
      addMessage({ role: "assistant", kind: "plan", plan: response.search_plan, threadId: response.thread_id });
      return;
    }
    setPending(null);
    if (response.status === "completed") {
      const saved = response.thread_id
        ? await api(`/api/v1/market-scout/${response.thread_id}`)
        : response;
      addMessage({ role: "assistant", kind: "brief", response: saved });
      return;
    }
    addMessage({
      role: "assistant",
      kind: "notice",
      text: response.error || response.brief?.summary || "The request could not be completed.",
    });
  }

  async function submitText(text) {
    const content = text.trim();
    if (!content || working || pending?.kind === "approval") return;
    setInput("");
    setError("");
    addMessage({ role: "user", kind: "text", text: content });
    setWorking(true);
    try {
      if (pending?.kind === "clarification") {
        setWorkingLabel("Updating the request…");
        const response = await api(`/api/v1/market-scout/${pending.threadId}/resume`, { answers: content });
        await showResponse(response);
      } else {
        setWorkingLabel("Preparing a search plan…");
        const response = await api("/api/v1/market-scout", { extra_details: content, include_himalayas: true });
        await showResponse(response);
      }
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setWorking(false);
      setWorkingLabel("");
    }
  }

  async function decidePlan(decision) {
    if (!pending || working) return;
    const current = pending;
    setError("");
    setWorking(true);
    setWorkingLabel("Searching postings and building the brief…");
    try {
      const response = await api(
        `/api/v1/market-scout/${current.threadId}/resume`,
        decision,
      );
      await showResponse(response);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setWorking(false);
      setWorkingLabel("");
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    void submitText(input);
  }

  return (
    <div className="app-shell">
      <SandTrail />
      <header className="topbar">
        <a className="brand" href="#main" aria-label="Joveo Talent Market Scout">
          <span className="brand-logo-wrap">
            <img
              className="brand-logo"
              src="https://d7umqicpi7263.cloudfront.net/img/product/66b3d48f-f426-45b5-a571-a57d497bab4a.com/41112c53a67aaf90f6f308727684ddcf"
              alt="Joveo"
            />
          </span>
        </a>
        <div className="topbar-copy">
          <span className="topbar-title">Talent Market Scout</span>
          <ul className="topbar-notes">
            <li>Evidence-led hiring research from live postings</li>
            
          </ul>
        </div>
      </header>

      <main id="main" className="chat-layout">
        <section className={`conversation ${messages.length ? "has-messages" : "is-empty"}`} aria-live="polite">
          {messages.length === 0 && (
            <div className="empty-state">
              <div className="scout-line" aria-hidden="true"><span /></div>
              <h1>Research a hiring market</h1>
              <p>Describe the role and location. The scout will check the market before it searches.</p>
            </div>
          )}

          {messages.map((message) => (
            <div className={`message-row ${message.role === "user" ? "from-user" : "from-assistant"}`} key={message.id}>
              {message.role === "assistant" && <span className="assistant-mark" aria-hidden="true" />}
              <div className="message-content">
                {message.kind === "text" && <p className="user-text">{message.text}</p>}
                {message.kind === "clarification" && (
                  <div className="clarification">
                    <p>I need one detail before I search</p>
                    <ul>{message.questions.map((question) => <li key={question}>{question}</li>)}</ul>
                  </div>
                )}
                {message.kind === "plan" && (
                  <PlanCard
                    plan={message.plan}
                    active={pending?.threadId === message.threadId}
                    busy={working}
                    onApprove={() => decidePlan({ decision: "approve" })}
                    onEdit={(editedQuery) => decidePlan({ decision: "edit", edited_query: editedQuery })}
                  />
                )}
                {message.kind === "brief" && <Brief response={message.response} />}
                {message.kind === "notice" && <p className="assistant-notice">{message.text}</p>}
              </div>
            </div>
          ))}

          {working && <p className="working-status" role="status">{workingLabel}</p>}
          {error && <p className="error-message" role="alert">{error}</p>}
          <div ref={endRef} />
        </section>

        <div className="composer-wrap">
          <form className="composer" onSubmit={handleSubmit}>
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  handleSubmit(event);
                }
              }}
              placeholder={pending?.kind === "clarification" ? "Answer the scout’s question" : "Ask about a role and location"}
              aria-label={pending?.kind === "clarification" ? "Answer the clarification question" : "Describe the market to research"}
              rows={1}
              disabled={working || pending?.kind === "approval"}
            />
            <button
              className="send-button"
              type="submit"
              aria-label={pending?.kind === "clarification" ? "Send answer" : "Send request"}
              disabled={working || pending?.kind === "approval" || !input.trim()}
            >
              <ArrowUp />
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}
