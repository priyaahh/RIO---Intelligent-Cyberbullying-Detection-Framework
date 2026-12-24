import { useCallback, useEffect, useState } from "react";
import { CATEGORIES, SEVERITIES, errorMessage, fetchAlerts } from "../api.js";
import AlertsCharts from "./AlertsCharts.jsx";

function formatTime(raw) {
  if (!raw) return "—";
  const str = String(raw);
  const d = new Date(str.replace(" ", "T"));
  if (Number.isNaN(d.getTime())) return str;
  return d.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function formatSeverity(sev) {
  const upper = (sev || "MEDIUM").toUpperCase();
  if (upper === "HIGH") return "High";
  if (upper === "LOW") return "Low";
  return "Medium";
}

function getSummaryLine(alerts, hasFilters) {
  if (alerts.length === 0) {
    return hasFilters
      ? "No alerts match the selected filters."
      : "No flagged comments have been recorded yet.";
  }
  const siteCounts = {};
  let highCount = 0;
  for (const a of alerts) {
    const site = a.site || "unknown";
    siteCounts[site] = (siteCounts[site] || 0) + 1;
    if ((a.severity || "").toUpperCase() === "HIGH") highCount += 1;
  }
  const sites = Object.entries(siteCounts).sort((a, b) => b[1] - a[1]);
  const [topSiteName, topSiteCount] = sites[0];
  const highText = `${highCount} high severity`;
  const siteText =
    sites.length === 1
      ? `Top site: ${topSiteName}.`
      : `Top site: ${topSiteName} (${topSiteCount} of ${alerts.length}).`;
  return hasFilters ? `${highText} matching filters. ${siteText}` : `${highText}. ${siteText}`;
}

function PageLink({ url, title, site }) {
  const label = title || site || "Open page";
  const isWebUrl =
    typeof url === "string" && (url.startsWith("http://") || url.startsWith("https://"));
  if (isWebUrl) {
    return (
      <a
        href={url}
        target="_blank"
        rel="noopener noreferrer"
        className="page-link"
        title={url}
      >
        {label}
      </a>
    );
  }
  return (
    <span className="page-link-static" title={url || ""}>
      {label}
    </span>
  );
}

function WindowDots() {
  return (
    <span className="window-dots" aria-hidden="true">
      <span className="window-dot dot-accent" />
      <span className="window-dot" />
      <span className="window-dot" />
    </span>
  );
}

export default function AlertsView({ onHealthError, demoActive = false }) {
  const [alerts, setAlerts] = useState([]);
  const [sites, setSites] = useState([]);
  const [filters, setFilters] = useState({ site: "", label: "", severity: "" });
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);
  const [revealedIds, setRevealedIds] = useState(() => new Set());

  const load = useCallback(
    async ({ silent = false } = {}) => {
      if (!silent) setLoading(true);
      try {
        const data = await fetchAlerts(filters);
        setAlerts(Array.isArray(data?.alerts) ? data.alerts : []);
        setSites(Array.isArray(data?.sites) ? data.sites : []);
        setError("");
        setLastUpdated(new Date());
      } catch (err) {
        const msg = errorMessage(err);
        setError(msg);
        onHealthError?.(msg);
      } finally {
        if (!silent) setLoading(false);
      }
    },
    [filters, onHealthError]
  );

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (!autoRefresh) return undefined;
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") {
        load({ silent: true });
      }
    }, 5000);
    return () => clearInterval(timer);
  }, [autoRefresh, load]);

  function toggleReveal(id) {
    setRevealedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function clearFilters() {
    setFilters({ site: "", label: "", severity: "" });
  }

  const hasFilters = Boolean(filters.site || filters.label || filters.severity);
  const hasDemoRows = alerts.some((a) => a.demo === true);
  const showDemoNote = demoActive || hasDemoRows;
  const headline =
    loading && alerts.length === 0 && !error
      ? "Loading alerts…"
      : `${alerts.length} ${alerts.length === 1 ? "comment" : "comments"} flagged`;

  return (
    <div className="alerts-page">
      {showDemoNote && (
        <p className="demo-note" role="status">
          <strong>Demo data</strong> — results come from word matching while no trained model is loaded.
        </p>
      )}

      <header className="alerts-hero">
        <h1>{headline}</h1>
        <p className="alerts-lead">{getSummaryLine(alerts, hasFilters)}</p>
      </header>

      {error && (
        <div className="flat-banner" role="alert">
          <span>{error}</span>
          <button type="button" className="btn small" onClick={() => load()}>
            Retry
          </button>
        </div>
      )}

      <section className="filter-bar" aria-label="Filter alerts">
        <div className="filter-group">
          <label className="filter-field">
            <span>Site</span>
            <select
              value={filters.site}
              onChange={(e) => setFilters((f) => ({ ...f, site: e.target.value }))}
            >
              <option value="">All sites</option>
              {sites.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="filter-field">
            <span>Label</span>
            <select
              value={filters.label}
              onChange={(e) => setFilters((f) => ({ ...f, label: e.target.value }))}
            >
              <option value="">All labels</option>
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>
          <label className="filter-field">
            <span>Severity</span>
            <select
              value={filters.severity}
              onChange={(e) => setFilters((f) => ({ ...f, severity: e.target.value }))}
            >
              <option value="">All severities</option>
              {SEVERITIES.map((s) => (
                <option key={s} value={s}>
                  {formatSeverity(s)}
                </option>
              ))}
            </select>
          </label>
          {hasFilters && (
            <button type="button" className="btn small" onClick={clearFilters}>
              Clear filters
            </button>
          )}
        </div>

        <div className="refresh-controls">
          <label className="inline-toggle">
            <input
              type="checkbox"
              checked={autoRefresh}
              onChange={(e) => setAutoRefresh(e.target.checked)}
            />
            <span>Auto-refresh</span>
          </label>
          <button type="button" className="btn small" onClick={() => load()} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
          {lastUpdated && (
            <span className="muted-meta">
              {lastUpdated.toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
              })}
            </span>
          )}
        </div>
      </section>

      <section className="window-panel table-window" aria-label="Flagged comments">
        <div className="window-bar">
          <span className="window-title">Flagged comments</span>
          <WindowDots />
        </div>

        {!loading && error && alerts.length === 0 ? (
          <div className="empty-state">
            <h3>API offline</h3>
            <p>
              Start the backend server with <code>uvicorn api.main:app --port 8000</code> and click Retry.
            </p>
          </div>
        ) : !loading && alerts.length === 0 ? (
          <div className="empty-state">
            <h3>{hasFilters ? "No matching alerts" : "No alerts recorded yet"}</h3>
            <p>
              {hasFilters
                ? "Try clearing your filters to see all captured comments."
                : "Enable the SafeShield extension on a site (such as extension/test-page.html) and scroll through comments to capture alerts here."}
            </p>
            {hasFilters && (
              <button type="button" className="btn small" onClick={clearFilters}>
                Clear filters
              </button>
            )}
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Comment</th>
                  <th>Label</th>
                  <th>Severity</th>
                  <th>Confidence</th>
                  <th>Site</th>
                  <th>Page</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((alert) => {
                  const isRevealed = revealedIds.has(alert.id);
                  const sevWord = formatSeverity(alert.severity);
                  const sevKey = sevWord.toLowerCase();
                  const pct = Math.round((alert.confidence || 0) * 100);
                  return (
                    <tr key={alert.id}>
                      <td className="cell-time" data-label="Time">
                        {formatTime(alert.created_at)}
                      </td>
                      <td className="cell-comment" data-label="Comment">
                        <button
                          type="button"
                          className={`comment-reveal ${isRevealed ? "revealed" : "blurred"}`}
                          onClick={() => toggleReveal(alert.id)}
                          aria-pressed={isRevealed}
                          title={isRevealed ? "Click to blur comment" : "Click to show comment"}
                        >
                          <span className="comment-text">{alert.text}</span>
                          {!isRevealed && <span className="reveal-hint">Show</span>}
                        </button>
                      </td>
                      <td className="cell-label" data-label="Label">
                        {alert.label}
                      </td>
                      <td data-label="Severity">
                        <span className="severity-indicator">
                          <span className={`sev-square sev-${sevKey}`} aria-hidden="true" />
                          <span>{sevWord}</span>
                        </span>
                      </td>
                      <td className="cell-num" data-label="Confidence">
                        {pct}%
                      </td>
                      <td className="cell-site" data-label="Site">
                        {alert.site}
                      </td>
                      <td className="cell-page" data-label="Page">
                        <PageLink url={alert.page_url} title={alert.page_title} site={alert.site} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <AlertsCharts alerts={alerts} />
    </div>
  );
}
