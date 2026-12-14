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
    <div className="evidence-details">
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
    </div>
  );
}

function MarkdownInline({ text }) {
  const pattern = /(\*\*[^*]+\*\*|\[[^\]]+\]\(https?:\/\/[^)]+\))/g;
  const parts = text.split(pattern).filter(Boolean);
  return parts.map((part, index) => {
    const bold = part.match(/^\*\*(.+)\*\*$/);
    if (bold) {
      const label = bold[1];
      const confidence = ["High", "Medium", "Low"].find((item) => item.toLowerCase() === label.toLowerCase());
      const outlook = ["Favourable", "Competitive", "Hard to fill"].find((item) => item.toLowerCase() === label.toLowerCase());
      if (confidence) return <span key={index} className={`confidence-badge confidence-${confidence.toLowerCase()}`}>{label}</span>;
      if (outlook) return <span key={index} className={`outlook-badge outlook-${outlook.toLowerCase().replaceAll(" ", "-")}`}>{label}</span>;
      if (label === "Not assessed") return <span key={index} className="outlook-badge outlook-not-assessed">{label}</span>;
      return <strong key={index}>{label}</strong>;
    }
    const link = part.match(/^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/);
    if (link) {
      return <a key={index} href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>;
    }
    return <span key={index}>{part}</span>;
  });
}

function MarkdownReport({ markdown }) {
  const lines = markdown.split(/\r?\n/);
  const blocks = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index].trim();
    if (!line) {
      index += 1;
      continue;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const Heading = `h${heading[1].length}`;
      const [title, badge] = heading[2].split(/\s+·\s+/);
      const confidence = ["High", "Medium", "Low"].find((item) => item.toLowerCase() === badge?.toLowerCase());
      blocks.push(
        <Heading key={`heading-${index}`}>
          <MarkdownInline text={title} />
          {confidence && <span className={`confidence-badge confidence-${confidence.toLowerCase()}`}>{confidence}</span>}
        </Heading>,
      );
      index += 1;
      continue;
    }

    const evidenceHeading = line.match(/^\*\*Evidence · (\d+) postings?\*\*$/);
    if (evidenceHeading) {
      const evidenceItems = [];
      index += 1;
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        evidenceItems.push(lines[index].trim().replace(/^[-*]\s+/, ""));
        index += 1;
      }
      const initiallyVisible = evidenceItems.slice(0, 3);
      const remaining = evidenceItems.slice(3);
      blocks.push(
        <section className="report-evidence" key={`evidence-${index}`} aria-label={`Evidence from ${evidenceItems.length} job postings`}>
          <strong>{`Evidence · ${evidenceHeading[1]} postings`}</strong>
          {initiallyVisible.length > 0 && (
            <ul>{initiallyVisible.map((item, itemIndex) => <li key={`evidence-item-${index}-${itemIndex}`}><MarkdownInline text={item} /></li>)}</ul>
          )}
          {remaining.length > 0 && (
            <details className="report-evidence-more">
              <summary>{`Show ${remaining.length} more posting${remaining.length === 1 ? "" : "s"}`}</summary>
              <ul>{remaining.map((item, itemIndex) => <li key={`evidence-more-${index}-${itemIndex}`}><MarkdownInline text={item} /></li>)}</ul>
            </details>
          )}
        </section>,
      );
      continue;
    }

    if (/^[-*]\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        const item = lines[index].trim().replace(/^[-*]\s+/, "");
        items.push(<li key={`item-${index}`}><MarkdownInline text={item} /></li>);
        index += 1;
      }
      blocks.push(<ul key={`list-${index}`}>{items}</ul>);
      continue;
    }

    const paragraph = [line];
    index += 1;
    while (index < lines.length && lines[index].trim() && !/^(#{1,3})\s+|^\s*[-*]\s+/.test(lines[index])) {
      paragraph.push(lines[index].trim());
      index += 1;
    }
    blocks.push(<p key={`paragraph-${index}`}><MarkdownInline text={paragraph.join(" ")} /></p>);
  }

  return <div className="report-markdown">{blocks}</div>;
}

function sourceFailures(brief) {
  const failurePattern = /provider returned HTTP|malformed tool output|request failed|failed after retries|rate.?limit|timed out|timeout|not configured/i;
  return (brief.source_notes || []).filter((note) => failurePattern.test(note));
}

function requestFromPlan(plan) {
  if (!plan) return null;
  return {
    role: plan.role || null,
    location: plan.location || null,
    country_code: plan.country_code || null,
    seniority: plan.seniority || null,
    work_mode: plan.work_mode || "any",
    currency: plan.currency || null,
    extra_details: plan.extra_details || null,
    include_himalayas: plan.include_himalayas ?? true,
  };
}

function Brief({ response, retryRequest, onRetry }) {
  const [expandedFinding, setExpandedFinding] = useState(null);
  const [reportOpen, setReportOpen] = useState(false);
  const brief = response.brief;
  if (!brief) return null;
  const sourceCounts = response.sources.join(" · ");
  const failedSources = sourceFailures(brief);
  const incomplete = response.postings_analyzed === 0 && failedSources.length > 0;
  const noMatches = response.postings_analyzed === 0 && failedSources.length === 0;
  const partial = response.postings_analyzed > 0 && failedSources.length > 0;
  const sparse = response.postings_analyzed > 0 && response.postings_analyzed < 10;
  const demand = brief.insights.filter((item) => item.dimension === "demand_volume");
  const compensation = brief.insights.filter((item) => item.dimension === "compensation");
  const skills = brief.insights.filter((item) => item.dimension === "skills");

  function insightCard(insight, index) {
    const key = `${insight.dimension}-${index}`;
    const isOpen = expandedFinding === key;
    const confidence = insight.confidence.toLowerCase();
    return (
      <div className={`insight-card ${isOpen ? "is-expanded" : ""}`} key={key}>
        <button
          className="insight-trigger"
          type="button"
          aria-expanded={isOpen}
          onClick={() => setExpandedFinding(isOpen ? null : key)}
        >
          <span className="insight-main-line">{insight.finding}</span>
          <span className="insight-action-line">
            <span className={`confidence-badge confidence-${confidence}`}>{insight.confidence}</span>
            <span className="insight-confidence">View postings</span>
          </span>
        </button>
        {isOpen && (
          <div className="insight-detail">
            <button
              className="detail-close"
              type="button"
              aria-label="Close sources"
              onClick={() => setExpandedFinding(null)}
            >
              ×
            </button>
            <p>{insight.finding}</p>
            <SourceLinks ids={insight.evidence_posting_ids} evidence={response.evidence_sources} />
            {!insight.evidence_posting_ids.length && <span className="no-evidence">No linked postings for this finding.</span>}
          </div>
        )}
      </div>
    );
  }

  return (
    <article className="brief">
      <p className="brief-summary">{brief.summary}</p>
      <p className="brief-meta">
        {sourceCounts || "Sources unavailable"}
      </p>

      {incomplete && (
        <section className="result-state result-state-incomplete" role="alert">
          <div>
            <h3>Search incomplete</h3>
            <p>No reliable local results were available because a job source failed. Retry after the source recovers.</p>
            <ul>{failedSources.map((failure) => <li key={failure}>{failure}</li>)}</ul>
          </div>
          {retryRequest && <button className="button-primary" type="button" onClick={() => onRetry(retryRequest)}>Retry search</button>}
        </section>
      )}

      {noMatches && !incomplete && (
        <section className="result-state result-state-empty" role="status">
          <h3>No matching postings found</h3>
          <p>The sources responded, but returned no locally scoped postings for this role. Try a broader title or location.</p>
        </section>
      )}

      {partial && (
        <section className="result-state result-state-partial" role="status">
          <h3>Some sources were unavailable</h3>
          <p>This brief uses the postings returned by available sources. Treat the market coverage as partial.</p>
          <ul>{failedSources.map((failure) => <li key={failure}>{failure}</li>)}</ul>
        </section>
      )}

      {sparse && (
        <p className="sparse-result-note" role="note">
          Small sample: {response.postings_analyzed} relevant posting{response.postings_analyzed === 1 ? "" : "s"}. Treat these findings as directional.
        </p>
      )}

      {!incomplete && !noMatches && <table className="findings-table">
        <thead>
          <tr><th scope="col">Dimension</th><th scope="col">Market findings</th></tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Demand &amp; volume</th>
            <td>{demand.length ? demand.map(insightCard) : <p className="empty-finding">No demand data available.</p>}</td>
          </tr>
          <tr>
            <th scope="row">Compensation</th>
            <td>{compensation.length ? compensation.map(insightCard) : <p className="empty-finding">No reliable compensation finding is available; postings may omit salary or report incompatible pay periods.</p>}</td>
          </tr>
          <tr>
            <th scope="row">Skills</th>
            <td>{skills.length ? skills.map(insightCard) : <p className="empty-finding">No recurring skills could be verified from the returned postings.</p>}</td>
          </tr>
        </tbody>
      </table>}

      <button
        className="report-toggle"
        type="button"
        aria-expanded={reportOpen}
        aria-controls={`report-panel-${response.thread_id}`}
        onClick={() => setReportOpen((open) => !open)}
      >
        Report
      </button>

      {reportOpen && (
        <aside className="report-panel" id={`report-panel-${response.thread_id}`} aria-label="Market scout report">
          <header className="report-panel-header">
            <span className="report-file-mark" aria-hidden="true">MD</span>
            <div>
              <h2>Market report</h2>
              <p>{brief.summary}</p>
            </div>
            <button
              className="report-close"
              type="button"
              aria-label="Close report"
              onClick={() => setReportOpen(false)}
            >
              ×
            </button>
          </header>
          <div className="report-panel-content">
            <MarkdownReport markdown={response.markdown || "# Talent Market Scout Brief\n\n" + brief.summary} />
          </div>
        </aside>
      )}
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
  const [errorRetry, setErrorRetry] = useState(null);
  const endRef = useRef(null);

  function addMessage(message) {
    setMessages((current) => [...current, { id: window.crypto?.randomUUID?.() ?? String(Date.now()), ...message }]);
    requestAnimationFrame(() => endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }));
  }

  async function showResponse(response, retryRequest = null) {
    if (response.status === "needs_clarification") {
      setPending({ kind: "clarification", threadId: response.thread_id, retryRequest });
      addMessage({ role: "assistant", kind: "clarification", questions: response.questions });
      return;
    }
    if (response.status === "needs_approval") {
      setPending({ kind: "approval", threadId: response.thread_id, retryRequest: requestFromPlan(response.search_plan) || retryRequest });
      addMessage({ role: "assistant", kind: "plan", plan: response.search_plan, threadId: response.thread_id });
      return;
    }
    setPending(null);
    if (response.status === "completed") {
      const saved = response.thread_id
        ? await api(`/api/v1/market-scout/${response.thread_id}`)
        : response;
      addMessage({ role: "assistant", kind: "brief", response: saved, retryRequest });
      return;
    }
    addMessage({
      role: "assistant",
      kind: "notice",
      text: response.error || response.brief?.summary || "The request could not be completed.",
      retryRequest: response.status === "failed" ? (requestFromPlan(response.search_plan) || retryRequest) : null,
    });
  }

  async function submitText(text) {
    const content = text.trim();
    if (!content || working || pending?.kind === "approval") return;
    let freshRunPayload = pending?.retryRequest || null;
    setInput("");
    setError("");
    setErrorRetry(null);
    addMessage({ role: "user", kind: "text", text: content });
    setWorking(true);
    try {
      if (pending?.kind === "clarification") {
        setWorkingLabel("Updating the request…");
        const response = await api(`/api/v1/market-scout/${pending.threadId}/resume`, { answers: content });
        await showResponse(response, pending.retryRequest);
      } else {
        setWorkingLabel("Preparing a search plan…");
        const retryRequest = { extra_details: content, include_himalayas: true };
        freshRunPayload = retryRequest;
        const response = await api("/api/v1/market-scout", retryRequest);
        await showResponse(response, retryRequest);
      }
    } catch (requestError) {
      setError(requestError.message);
      setErrorRetry(freshRunPayload);
    } finally {
      setWorking(false);
      setWorkingLabel("");
    }
  }

  async function decidePlan(decision) {
    if (!pending || working) return;
    const current = pending;
    setError("");
    setErrorRetry(null);
    setWorking(true);
    setWorkingLabel("Searching postings and building the brief…");
    try {
      const response = await api(
        `/api/v1/market-scout/${current.threadId}/resume`,
        decision,
      );
      await showResponse(response, current.retryRequest);
    } catch (requestError) {
      setError(requestError.message);
      setErrorRetry(current.retryRequest);
    } finally {
      setWorking(false);
      setWorkingLabel("");
    }
  }

  async function retrySearch(retryRequest) {
    if (!retryRequest || working) return;
    setError("");
    setErrorRetry(null);
    setWorking(true);
    setWorkingLabel("Retrying the search with the same criteria…");
    try {
      const response = await api("/api/v1/market-scout", retryRequest);
      await showResponse(response, retryRequest);
    } catch (requestError) {
      setError(requestError.message);
      setErrorRetry(retryRequest);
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
                {message.kind === "brief" && <Brief response={message.response} retryRequest={message.retryRequest} onRetry={retrySearch} />}
                {message.kind === "notice" && (
                  <div className="assistant-notice">
                    <p>{message.text}</p>
                    {message.retryRequest && <button className="button-quiet" type="button" onClick={() => retrySearch(message.retryRequest)} disabled={working}>Retry as a new search</button>}
                  </div>
                )}
              </div>
            </div>
          ))}

          {working && <p className="working-status" role="status">{workingLabel}</p>}
          {error && (
            <div className="error-message" role="alert">
              <span>{error}</span>
              {errorRetry && <button className="button-quiet" type="button" onClick={() => retrySearch(errorRetry)} disabled={working}>Retry as a new search</button>}
            </div>
          )}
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
