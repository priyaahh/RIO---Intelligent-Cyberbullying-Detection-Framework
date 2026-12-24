// RIO Cyberbullying Detection - Popup Script
// Uses strictly textContent (never innerHTML) and delegates all API calls to
// the background service worker.

const CATEGORIES = ["Threat", "Hate Speech", "Harassment", "Insult"];

const els = {
  statusPill: document.getElementById("status-pill"),
  demoBanner: document.getElementById("demo-banner"),
  offlineBanner: document.getElementById("offline-banner"),
  offlineText: document.getElementById("offline-text"),
  retryBtn: document.getElementById("retry-btn"),
  globalToggle: document.getElementById("global-toggle"),
  siteOrigin: document.getElementById("site-origin"),
  siteToggleBtn: document.getElementById("site-toggle-btn"),
  siteFeedback: document.getElementById("site-feedback"),
  scannedCount: document.getElementById("scanned-count"),
  flaggedCount: document.getElementById("flagged-count"),
  breakdownList: document.getElementById("breakdown-list"),
  recentFlags: document.getElementById("recent-flags"),
  selectionPanel: document.getElementById("selection-panel"),
  selectionResult: document.getElementById("selection-result"),
};

let activeTab = null;
let currentState = null;

function setFeedback(message = "") {
  els.siteFeedback.textContent = message;
  els.siteFeedback.hidden = !message;
}

function renderStatus(state) {
  const { enabled, siteEnabled, health } = state;
  const offline = health?.online === false;
  const demo = health?.online === true && health?.mockMode === true;

  els.demoBanner.hidden = !demo;
  els.offlineBanner.hidden = !offline;
  if (offline) {
    els.offlineText.textContent =
      health?.error || "API offline: can't reach http://127.0.0.1:8000.";
  }

  els.statusPill.className = "status-pill";
  if (offline) {
    els.statusPill.textContent = "API offline";
    els.statusPill.classList.add("offline");
  } else if (!enabled) {
    els.statusPill.textContent = "Off";
  } else if (!siteEnabled) {
    els.statusPill.textContent = "Site off";
  } else if (demo) {
    els.statusPill.textContent = "Demo mode";
    els.statusPill.classList.add("demo");
  } else {
    els.statusPill.textContent = "Active";
    els.statusPill.classList.add("active");
  }
}

function renderSiteControl(state) {
  const { urlInfo, siteEnabled } = state;
  if (!urlInfo || !urlInfo.supported) {
    els.siteOrigin.textContent = urlInfo?.reason || "Unsupported page";
    els.siteToggleBtn.disabled = true;
    els.siteToggleBtn.textContent = "Unavailable";
    els.siteToggleBtn.className = "btn";
    return;
  }

  els.siteOrigin.textContent = urlInfo.hostLabel;
  els.siteOrigin.title = urlInfo.origin;
  els.siteToggleBtn.disabled = false;
  els.siteToggleBtn.textContent = siteEnabled ? "Disable" : "Enable";
  els.siteToggleBtn.className = siteEnabled ? "btn" : "btn primary";
}

function renderBreakdown(stats) {
  const categories = stats?.categories || {};
  const maxVal = Math.max(1, stats?.flagged || 0);
  els.breakdownList.textContent = "";

  for (const label of CATEGORIES) {
    const count = categories[label] || 0;
    const row = document.createElement("div");
    row.className = "breakdown-row";

    const name = document.createElement("span");
    name.textContent = label;

    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = maxVal;
    meter.value = count;
    meter.setAttribute("aria-label", `${label}: ${count}`);

    const countEl = document.createElement("span");
    countEl.className = "breakdown-count";
    countEl.textContent = String(count);

    row.append(name, meter, countEl);
    els.breakdownList.appendChild(row);
  }
}

function renderRecentFlags(stats) {
  const flags = Array.isArray(stats?.recentFlags) ? stats.recentFlags : [];
  els.recentFlags.textContent = "";

  if (flags.length === 0) {
    const empty = document.createElement("li");
    empty.className = "empty";
    empty.textContent = "No flagged comments on this tab yet.";
    els.recentFlags.appendChild(empty);
    return;
  }

  for (const item of flags.slice(0, 5)) {
    const li = document.createElement("li");
    const severity = (item.severity || "MEDIUM").toUpperCase();
    li.dataset.severity = severity;

    const snippet = document.createElement("span");
    snippet.className = "flag-snippet";
    snippet.textContent = item.snippet || "(comment)";

    const meta = document.createElement("span");
    meta.className = "flag-meta";

    const label = document.createElement("span");
    label.className = "flag-label";
    label.textContent = item.label || "Flagged";

    const sev = document.createElement("span");
    sev.className = "sev-tag";
    sev.dataset.severity = severity;
    sev.textContent = severity;

    const conf = document.createElement("span");
    conf.textContent = `${Math.round((item.confidence || 0) * 100)}%`;

    meta.append(label, sev, conf);
    if (item.time) {
      const time = document.createElement("span");
      time.textContent = item.time;
      meta.appendChild(time);
    }

    li.append(snippet, meta);
    els.recentFlags.appendChild(li);
  }
}

function renderLastSelection(selection) {
  if (!selection) {
    els.selectionPanel.hidden = true;
    return;
  }

  els.selectionPanel.hidden = false;
  els.selectionResult.textContent = "";
  els.selectionResult.className = "selection-card";

  if (selection.offline) {
    els.selectionResult.classList.add("offline");
    const title = document.createElement("strong");
    title.textContent = "API offline";
    const meta = document.createElement("span");
    meta.className = "selection-meta";
    meta.textContent = selection.error || "Could not analyze selected text.";
    els.selectionResult.append(title, meta);
    return;
  }

  if (selection.is_cyberbullying) {
    els.selectionResult.classList.add("flagged");
  }

  const title = document.createElement("strong");
  title.textContent = selection.is_cyberbullying
    ? selection.primary_label
    : "Not cyberbullying";

  const details = document.createElement("span");
  details.className = "selection-meta";
  const pct = Math.round((selection.confidence || 0) * 100);
  const demoNote = selection.mockMode ? " \u2022 Demo mode" : "";
  details.textContent = `Severity: ${selection.severity} \u2022 Confidence: ${pct}%${demoNote}`;

  const quote = document.createElement("span");
  quote.className = "selection-meta";
  quote.textContent = selection.snippet ? `"${selection.snippet}"` : "";

  els.selectionResult.append(title, details);
  if (selection.snippet) els.selectionResult.appendChild(quote);
}

function render(state) {
  currentState = state;
  els.globalToggle.checked = state.enabled === true;
  renderStatus(state);
  renderSiteControl(state);

  els.scannedCount.textContent = String(state.stats?.scanned || 0);
  els.flaggedCount.textContent = String(state.stats?.flagged || 0);
  renderBreakdown(state.stats);
  renderRecentFlags(state.stats);
  renderLastSelection(state.lastSelectionCheck);
}

async function loadState(forceHealth = false) {
  if (!activeTab) {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    activeTab = tab || null;
  }

  const response = await chrome.runtime.sendMessage({
    type: "RIO_GET_TAB_STATE",
    tabId: activeTab?.id,
    url: activeTab?.url || "",
    forceHealth,
  });

  if (response?.ok) {
    render(response);
  }
}

els.globalToggle.addEventListener("change", async () => {
  setFeedback("");
  await chrome.runtime.sendMessage({
    type: "RIO_SET_ENABLED",
    enabled: els.globalToggle.checked,
  });
  await loadState(false);
});

els.retryBtn.addEventListener("click", async () => {
  els.retryBtn.disabled = true;
  await loadState(true);
  els.retryBtn.disabled = false;
});

els.siteToggleBtn.addEventListener("click", async () => {
  if (!currentState?.urlInfo?.supported) return;
  setFeedback("");
  els.siteToggleBtn.disabled = true;

  const { urlInfo, siteEnabled } = currentState;

  try {
    if (siteEnabled) {
      await chrome.runtime.sendMessage({
        type: "RIO_DISABLE_SITE",
        origin: urlInfo.origin,
      });
    } else {
      if (urlInfo.isFile && chrome.extension?.isAllowedFileSchemeAccess) {
        const allowed = await chrome.extension.isAllowedFileSchemeAccess();
        if (!allowed) {
          setFeedback(
            'Enable "Allow access to file URLs" in chrome://extensions, or serve test-page.html over http://127.0.0.1.'
          );
          els.siteToggleBtn.disabled = false;
          return;
        }
      }

      // Must be invoked directly from the user click gesture.
      const granted = await chrome.permissions.request({
        origins: [urlInfo.pattern],
      });
      if (!granted) {
        setFeedback("Permission denied. SafeShield will not scan this site.");
        els.siteToggleBtn.disabled = false;
        return;
      }

      const res = await chrome.runtime.sendMessage({
        type: "RIO_ENABLE_SITE",
        origin: urlInfo.origin,
      });
      if (!res?.ok) {
        setFeedback(res?.error || "Could not enable SafeShield on this site.");
      }
    }
  } catch (err) {
    setFeedback(err?.message || "Could not update site permission.");
  }

  await loadState(false);
  els.siteToggleBtn.disabled = false;
});

// Live-refresh popup stats while scanning happens on the active tab.
chrome.storage.onChanged.addListener((changes, area) => {
  if (
    area === "session" &&
    (changes.tabStats || changes.lastSelectionCheck)
  ) {
    loadState(false);
  }
  if (area === "local" && (changes.enabled || changes.enabledSites || changes.health)) {
    loadState(false);
  }
});

loadState(true);
