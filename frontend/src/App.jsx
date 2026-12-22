import { useEffect, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

async function request(path, options) {
  const res = await fetch(API + path, options);
  if (!res.ok) throw new Error(`The API returned an error (${res.status}).`);
  return res.json();
}

// History rows may arrive as arrays or objects
const toRow = (r) =>
  Array.isArray(r)
    ? { id: r[0], comment: r[1], prediction: r[2], confidence: r[3], date: r[4] }
    : { ...r, date: r.created_at };

export default function App() {
  const [tab, setTab] = useState("analyse");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [demo, setDemo] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const fail = (e) =>
    setError(e instanceof TypeError ? "Can't reach the API. Check that uvicorn is running." : e.message);

  useEffect(() => {
    request("/health").then((h) => setDemo(h.mock_mode_active)).catch(fail);
  }, []);

  async function analyse() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      setResult(await request("/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      }));
    } catch (e) {
      fail(e);
    }
    setBusy(false);
  }

  async function openHistory() {
    setTab("history");
    setError("");
    try {
      const data = await request("/history");
      setHistory(data.records.map(toRow));
    } catch (e) {
      fail(e);
    }
  }

  const scores = result?.per_model_scores?.ensemble
    ?? Object.values(result?.per_model_scores ?? {})[0]
    ?? {};

  return (
    <main>
      <header>
        <h1>RIO</h1>
        <p>Check a comment for cyberbullying.</p>
      </header>

      {demo && (
        <p className="demo">Demo mode: no trained model is loaded. Results come from word matching.</p>
      )}

      <nav>
        <button className={tab === "analyse" ? "on" : ""} onClick={() => setTab("analyse")}>Analyse</button>
        <button className={tab === "history" ? "on" : ""} onClick={openHistory}>History</button>
      </nav>

      {error && <p className="error">{error}</p>}

      {tab === "analyse" ? (
        <>
          <textarea
            aria-label="Comment to analyse"
            placeholder="Type or paste a comment"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <button className="primary" onClick={analyse} disabled={busy || !text.trim()}>
            {busy ? "Analysing…" : "Analyse comment"}
          </button>

          {result && (
            <section className={`verdict ${result.is_cyberbullying ? "flagged" : "safe"}`}>
              <h2>{result.is_cyberbullying ? result.primary_label : "Not cyberbullying"}</h2>
              <p>Severity: {result.severity.toLowerCase()}. Confidence: {Math.round(result.confidence * 100)}%.</p>
              {Object.entries(scores).map(([label, value]) => (
                <label key={label}>
                  <span>{label}</span>
                  <meter min="0" max="1" value={value} />
                  <span>{Math.round(value * 100)}%</span>
                </label>
              ))}
            </section>
          )}
        </>
      ) : (
        <ul>
          {history.length === 0 && <li>No comments analysed yet.</li>}
          {history.map((r) => (
            <li key={r.id}>
              <q>{r.comment}</q>
              <small>{r.prediction}, {r.date}</small>
            </li>
          ))}
        </ul>
      )}
    </main>
  );
}
