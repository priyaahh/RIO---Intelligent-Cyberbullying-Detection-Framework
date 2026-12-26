import { useCallback, useEffect, useState } from "react";
import { analyzeComment, errorMessage, fetchHealth, fetchHistory } from "./api.js";
import AlertsView from "./components/AlertsView.jsx";
import "./App.css";

// History rows may arrive as arrays or objects
const toRow = (r) =>
  Array.isArray(r)
    ? { id: r[0], comment: r[1], prediction: r[2], confidence: r[3], date: r[4] }
    : { ...r, date: r.created_at };

const NAV_ITEMS = [
  { id: "analyse", label: "Analyse" },
  { id: "alerts", label: "Alerts" },
  { id: "history", label: "History" },
];

export default function App() {
  const [tab, setTab] = useState("alerts");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [health, setHealth] = useState({ checked: false, online: false, demo: false });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const checkApiHealth = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth({ checked: true, online: true, demo: h.mock_mode_active === true });
      setError("");
    } catch (e) {
      setHealth({ checked: true, online: false, demo: false });
      setError(errorMessage(e));
    }
  }, []);

  useEffect(() => {
    checkApiHealth();
  }, [checkApiHealth]);

  const handleHealthError = useCallback((msg) => {
    setHealth({ checked: true, online: false, demo: false });
    setError(msg);
  }, []);

  async function analyse() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const data = await analyzeComment(text);
      setResult(data);
      setHealth((prev) => ({ ...prev, checked: true, online: true }));
    } catch (e) {
      handleHealthError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }

  async function openHistory() {
    setTab("history");
    setError("");
    try {
      const data = await fetchHistory();
      setHistory((data.records || []).map(toRow));
      setHealth((prev) => ({ ...prev, checked: true, online: true }));
    } catch (e) {
      handleHealthError(errorMessage(e));
    }
  }

  function handleNav(id) {
    if (id === "history") openHistory();
    else {
      setTab(id);
      setError("");
    }
  }

  const scores =
    result?.per_model_scores?.deberta_raw ?? result?.per_model_scores?.ensemble ??
    Object.values(result?.per_model_scores ?? {})[0] ??
    {};

  return (
    <div className="app-shell">
      <header className="topbar-wrap">
        <div className="topbar" role="navigation" aria-label="Primary navigation">
          <span className="brand-wordmark">SafeShield</span>
          <nav className="topbar-nav">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                className={`nav-btn ${tab === item.id ? "active" : ""}`}
                onClick={() => handleNav(item.id)}
                aria-current={tab === item.id ? "page" : undefined}
              >
                {item.label}
              </button>
            ))}
          </nav>
          <span className="topbar-status">
            {!health.checked
              ? "Checking API…"
              : !health.online
                ? "API offline"
                : health.demo
                  ? "Demo mode"
                  : "API online"}
          </span>
        </div>
      </header>

      <main className="main-content">
        {tab === "alerts" && (
          <AlertsView
            onHealthError={handleHealthError}
            demoActive={health.online && health.demo}
          />
        )}

        {tab === "analyse" && (
          <div className="view-stack narrow">
            {health.online && health.demo && (
              <p className="demo-note">
                <strong>Demo data</strong> — results come from word matching while no trained model is loaded.
              </p>
            )}
            <div className="page-top">
              <div>
                <h2>Analyse comment</h2>
                <p className="page-desc">
                  Check a single comment against the SafeShield multi-agent detection pipeline.
                </p>
              </div>
            </div>

            {error && (
              <div className="flat-banner" role="alert">
                <span>{error}</span>
                <button type="button" className="btn small" onClick={checkApiHealth}>
                  Retry
                </button>
              </div>
            )}

            <section className="window-panel pad-body">
              <textarea
                aria-label="Comment to analyse"
                placeholder="Type or paste a comment to check…"
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <div className="analyse-actions">
                <button
                  type="button"
                  className="btn primary"
                  onClick={analyse}
                  disabled={busy || !text.trim()}
                >
                  {busy ? "Analysing…" : "Analyse comment"}
                </button>
                {text && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() => {
                      setText("");
                      setResult(null);
                    }}
                  >
                    Clear
                  </button>
                )}
              </div>
            </section>

            {result && (
              <section className="window-panel pad-body verdict">
                <div className="verdict-head">
                  <h3>{result.primary_label || "Not cyberbullying"}</h3>
                  <span className="severity-indicator">
                    <span
                      className={`sev-square sev-${(result.severity || "LOW").toLowerCase()}`}
                      aria-hidden="true"
                    />
                    <span>
                      {(result.severity || "LOW").charAt(0).toUpperCase() +
                        (result.severity || "LOW").slice(1).toLowerCase()}
                    </span>
                  </span>
                </div>
                <p className="verdict-meta">
                  {result.model_flags?.some(f => f.startsWith("rule_")) ? "Rule match - model signal" : result.model_flags?.includes("review_reaction") ? "Toxicity score" : "Score"}: <strong>{Math.round((result.confidence || 0) * 100)}%</strong>
                </p>
                <div className="score-list">
                  {Object.entries(scores).map(([label, value]) => (
                    <label key={label} className="score-row">
                      <span>{label}</span>
                      <meter min="0" max="1" value={value} />
                      <span className="score-pct">{Math.round(value * 100)}%</span>
                    </label>
                  ))}
                </div>
              </section>
            )}
          </div>
        )}

        {tab === "history" && (
          <div className="view-stack">
            <div className="page-top">
              <div>
                <h2>Analysis history</h2>
                <p className="page-desc">
                  All comments evaluated through the SafeShield pipeline and stored in SQLite.
                </p>
              </div>
              <button type="button" className="btn small" onClick={openHistory}>
                Refresh
              </button>
            </div>

            {error && (
              <div className="flat-banner" role="alert">
                <span>{error}</span>
                <button type="button" className="btn small" onClick={openHistory}>
                  Retry
                </button>
              </div>
            )}

            <section className="window-panel table-window">
              {history.length === 0 ? (
                <div className="empty-state">
                  <h3>No comments analysed yet</h3>
                  <p>Use the Analyse tab or scan comments with the SafeShield extension to populate history.</p>
                </div>
              ) : (
                <div className="table-scroll">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Date</th>
                        <th>Comment</th>
                        <th>Prediction</th>
                        <th>Confidence</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.map((r) => (
                        <tr key={r.id}>
                          <td className="cell-time" data-label="Date">{r.date}</td>
                          <td data-label="Comment" className="history-comment">{r.comment}</td>
                          <td data-label="Prediction" className="cell-label">{r.prediction}</td>
                          <td className="cell-num" data-label="Confidence">
                            {typeof r.confidence === "number" ? `${Math.round(r.confidence * 100)}%` : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
