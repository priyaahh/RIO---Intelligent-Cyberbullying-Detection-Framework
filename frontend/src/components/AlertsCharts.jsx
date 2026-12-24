import { CATEGORIES } from "../api.js";

function countByCategory(alerts) {
  const counts = Object.fromEntries(CATEGORIES.map((c) => [c, 0]));
  for (const a of alerts) {
    const key = a.label || "Insult";
    counts[key] = (counts[key] || 0) + 1;
  }
  return Object.entries(counts)
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value);
}

function countBySite(alerts) {
  const counts = {};
  for (const a of alerts) {
    const key = a.site || "unknown";
    counts[key] = (counts[key] || 0) + 1;
  }
  return Object.entries(counts)
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value)
    .slice(0, 5);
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

function SmallBarWindow({ title, rows, emptyText }) {
  const maxVal = Math.max(1, ...rows.map((r) => r.value));
  const hasData = rows.some((r) => r.value > 0);

  return (
    <article className="window-panel chart-window">
      <div className="window-bar">
        <span className="window-title">{title}</span>
        <WindowDots />
      </div>
      <div className="window-body">
        {!hasData ? (
          <p className="chart-empty">{emptyText}</p>
        ) : (
          <div className="hbar-list" role="list" aria-label={title}>
            {rows.map((row, idx) => {
              const pct = (row.value / maxVal) * 100;
              return (
                <div
                  key={row.name}
                  className="hbar-row"
                  role="listitem"
                  title={`${row.name}: ${row.value}`}
                >
                  <span className="hbar-label">{row.name}</span>
                  <div className="hbar-track">
                    <div
                      className={`hbar-fill ${idx === 0 && row.value > 0 ? "is-accent" : ""}`}
                      style={{ width: `${row.value > 0 ? Math.max(pct, 5) : 0}%` }}
                    />
                  </div>
                  <span className="hbar-value">{row.value}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </article>
  );
}

export default function AlertsCharts({ alerts }) {
  const categoryRows = countByCategory(alerts);
  const siteRows = countBySite(alerts);

  return (
    <section className="charts-grid" aria-label="Alert breakdown">
      <SmallBarWindow
        title="By category"
        rows={categoryRows}
        emptyText="No alerts yet."
      />
      <SmallBarWindow
        title="By site"
        rows={siteRows}
        emptyText="No sites recorded yet."
      />
    </section>
  );
}
