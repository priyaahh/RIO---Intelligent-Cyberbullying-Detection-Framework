// RIO Cyberbullying Detection - Manifest V3 Background Service Worker
// Handles all API calls, session-scoped deduplication cache, per-tab stats,
// toolbar badge updates, dynamic per-site content script registration,
// and the "Check with RIO" context menu action.

const API_BASE = "http://127.0.0.1:8000";
const CONTEXT_MENU_ID = "rio-check-selection";
const CONTENT_SCRIPT_ID = "rio-content-script";
const CATEGORIES = ["Threat", "Hate Speech", "Harassment", "Insult"];
const MAX_CACHE_ENTRIES = 500;
const MAX_SENT_ALERTS = 500;
const MAX_RECENT_FLAGS = 10;
const MAX_TEXT_LENGTH = 2000;
const HEALTH_STALE_MS = 30000;
const HEALTH_TIMEOUT_MS = 8000;
const ANALYZE_TIMEOUT_MS = 25000; // RIO bounded batches v2
const YOUTUBE_HOSTS = new Set(["youtube.com", "www.youtube.com", "m.youtube.com"]);

const BADGE_COLORS = {
  flag: "#c2334d",
  offline: "#d99a00",
  text: "#ffffff",
};

// In-memory map only used to coalesce concurrent in-flight API calls within
// the same service worker activation; all durable state lives in chrome.storage.
const inFlightTexts = new Map();

// Serialize read-modify-write operations on chrome.storage.session so concurrent
// batches never clobber each other's cache entries or tab counters.
let stateLock = Promise.resolve();
function withLock(fn) {
  const next = stateLock.then(fn, fn);
  stateLock = next.catch(() => {});
  return next;
}

function normalizeText(text) {
  if (typeof text !== "string") return "";
  return text.replace(/\s+/g, " ").trim().slice(0, MAX_TEXT_LENGTH);
}

function makeSnippet(text, maxLen = 110) {
  const clean = normalizeText(text);
  return clean.length > maxLen ? clean.slice(0, maxLen - 1) + "\u2026" : clean;
}

// Strip query strings and #fragments from page_url.
// Exception: on YouTube /watch pages, keep only the `v` query parameter.
function sanitizePageUrl(rawUrl) {
  if (!rawUrl || typeof rawUrl !== "string") return "";
  try {
    const parsed = new URL(rawUrl.trim());
    const host = (parsed.hostname || "").toLowerCase();
    const isYouTubeWatch =
      YOUTUBE_HOSTS.has(host) && parsed.pathname.replace(/\/+$/, "") === "/watch";
    const videoId = isYouTubeWatch ? parsed.searchParams.get("v") : null;
    parsed.search = "";
    parsed.hash = "";
    if (videoId && videoId.trim()) {
      parsed.searchParams.set("v", videoId.trim());
    }
    return parsed.toString();
  } catch {
    return rawUrl.split("#")[0].split("?")[0].trim();
  }
}

function extractSiteLabel(rawUrl) {
  if (!rawUrl || typeof rawUrl !== "string") return "unknown";
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "file:") return "local-file";
    return parsed.hostname || parsed.host || "unknown";
  } catch {
    return "unknown";
  }
}

function emptyCategories() {
  const map = {};
  for (const cat of CATEGORIES) map[cat] = 0;
  return map;
}

function emptyTabStats(origin = "", url = "") {
  return {
    origin,
    url,
    scanned: 0,
    flagged: 0,
    categories: emptyCategories(),
    recentFlags: [],
  };
}

function parseUrlInfo(rawUrl) {
  if (!rawUrl || typeof rawUrl !== "string") return null;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "file:") {
      return {
        supported: true,
        isFile: true,
        origin: "file://",
        hostLabel: "Local file (file://)",
        pattern: "file:///*",
      };
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return { supported: false, reason: "Unsupported page" };
    }
    if (parsed.hostname === "chromewebstore.google.com" || parsed.hostname === "chrome.google.com") {
      return { supported: false, reason: "Protected browser store page" };
    }
    return {
      supported: true,
      isFile: false,
      origin: parsed.origin,
      hostLabel: parsed.host,
      pattern: `${parsed.protocol}//${parsed.hostname}/*`,
    };
  } catch {
    return null;
  }
}

async function getLocalState() {
  const data = await chrome.storage.local.get({
    enabled: false,
    enabledSites: [],
    health: { online: false, mockMode: false, checkedAt: 0, error: "" },
  });
  return {
    enabled: data.enabled === true,
    enabledSites: Array.isArray(data.enabledSites) ? data.enabledSites : [],
    health: data.health || { online: false, mockMode: false, checkedAt: 0, error: "" },
  };
}

async function getSessionState() {
  const data = await chrome.storage.session.get({
    textCache: {},
    sentAlerts: {},
    tabStats: {},
    lastSelectionCheck: null,
  });
  return {
    textCache: data.textCache && typeof data.textCache === "object" ? data.textCache : {},
    sentAlerts: data.sentAlerts && typeof data.sentAlerts === "object" ? data.sentAlerts : {},
    tabStats: data.tabStats && typeof data.tabStats === "object" ? data.tabStats : {},
    lastSelectionCheck: data.lastSelectionCheck || null,
  };
}

// Tracks alert keys currently being POSTed so concurrent duplicate elements
// on the same page don't race before sentAlerts is updated.
const inFlightAlerts = new Set();

async function postAlertToApi({ text, label, severity, confidence, url, pageTitle, demo }) {
  const cleanText = normalizeText(text);
  const cleanUrl = sanitizePageUrl(url);
  if (!cleanText || !cleanUrl) return;

  const dedupeKey = `${cleanUrl}\n${cleanText}`;
  if (inFlightAlerts.has(dedupeKey)) return;

  const { sentAlerts } = await getSessionState();
  if (Object.prototype.hasOwnProperty.call(sentAlerts, dedupeKey)) return;

  inFlightAlerts.add(dedupeKey);
  try {
    const { health } = await getLocalState();
    const isDemo = typeof demo === "boolean" ? demo : health?.mockMode === true;
    const res = await fetchWithTimeout(`${API_BASE}/alerts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: cleanText,
        label: label || "Insult",
        severity: (severity || "MEDIUM").toUpperCase(),
        confidence: typeof confidence === "number" ? Math.max(0, Math.min(1, confidence)) : 0,
        site: extractSiteLabel(cleanUrl),
        page_url: cleanUrl,
        page_title: typeof pageTitle === "string" ? pageTitle.trim().slice(0, 300) : "",
        demo: isDemo,
      }),
    });

    if (res.ok) {
      await withLock(async () => {
        const current = await getSessionState();
        const nextSent = current.sentAlerts;
        nextSent[dedupeKey] = 1;
        const keys = Object.keys(nextSent);
        if (keys.length > MAX_SENT_ALERTS) {
          const overflow = keys.length - MAX_SENT_ALERTS;
          for (let i = 0; i < overflow; i += 1) {
            delete nextSent[keys[i]];
          }
        }
        await chrome.storage.session.set({ sentAlerts: nextSent });
      });
    }
  } catch {
    // Do not mark dedupeKey as sent when the API is offline so it can retry later.
  } finally {
    inFlightAlerts.delete(dedupeKey);
  }
}

async function fetchWithTimeout(url, options = {}, timeoutMs = ANALYZE_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function toVerdict(raw) {
  const severity = typeof raw?.severity === "string" ? raw.severity.toUpperCase() : "LOW";
  const primaryLabel = typeof raw?.primary_label === "string" ? raw.primary_label : "Not Cyberbullying";
  const confidence = typeof raw?.confidence === "number" ? Math.max(0, Math.min(1, raw.confidence)) : 0;
  return {
    is_cyberbullying: raw?.is_cyberbullying === true,
    primary_label: primaryLabel,
    ruleMatch: Array.isArray(raw?.model_flags) && raw.model_flags.some(f => f === "rule_threat" || f === "rule_harassment"),
    review: raw?.model_flags?.includes("review_reaction") === true,
    confidence,
    severity,
  };
}

async function saveHealth(health) {
  await chrome.storage.local.set({ health });
  await refreshAllOpenTabBadges();
  return health;
}

async function checkHealth(force = false) {
  const { health } = await getLocalState();
  if (!force && health.checkedAt && Date.now() - health.checkedAt < HEALTH_STALE_MS) {
    return health;
  }

  try {
    const res = await fetchWithTimeout(`${API_BASE}/health`, { method: "GET" }, HEALTH_TIMEOUT_MS);
    if (!res.ok) {
      return await saveHealth({
        online: false,
        mockMode: false,
        checkedAt: Date.now(),
        error: `The API returned an error (${res.status}).`,
      });
    }
    const data = await res.json();
    return await saveHealth({
      online: true,
      mockMode: data?.mock_mode_active === true,
      checkedAt: Date.now(),
      error: "",
    });
  } catch (err) {
    const isAbort = err?.name === "AbortError";
    return await saveHealth({
      online: false,
      mockMode: false,
      checkedAt: Date.now(),
      error: isAbort
        ? "API request timed out. Check that uvicorn is running at http://127.0.0.1:8000."
        : "Can't reach the API at http://127.0.0.1:8000. Check that uvicorn is running.",
    });
  }
}

async function cacheVerdicts(entries) {
  if (!entries.length) return;
  await withLock(async () => {
    const { textCache } = await getSessionState();
    for (const [key, verdict] of entries) {
      // Refresh insertion order on update.
      if (Object.prototype.hasOwnProperty.call(textCache, key)) {
        delete textCache[key];
      }
      textCache[key] = verdict;
    }
    const keys = Object.keys(textCache);
    if (keys.length > MAX_CACHE_ENTRIES) {
      const overflow = keys.length - MAX_CACHE_ENTRIES;
      for (let i = 0; i < overflow; i += 1) {
        delete textCache[keys[i]];
      }
    }
    await chrome.storage.session.set({ textCache });
  });
}

// Keep requests small for CPU inference. Preserve comment order and partial results.
async function analyzeBatch(rawTexts) {
  const keys = [...new Set((Array.isArray(rawTexts) ? rawTexts : [])
    .map(t => normalizeText(t)).filter(t => t.length >= 3))];
  if (keys.length <= 5) return analyzeChunk(keys);
  const out = { ok: true, offline: false, results: {}, fromApiCount: 0, fromCacheCount: 0 };
  for (let start = 0; start < keys.length; start += 5) {
    const part = await analyzeChunk(keys.slice(start, start + 5));
    Object.assign(out.results, part.results);
    out.mockMode = part.mockMode;
    out.fromApiCount += part.fromApiCount;
    out.fromCacheCount += part.fromCacheCount;
    if (part.offline || !part.ok) {
      out.offline = part.offline;
      out.error = part.error;
      out.ok = Object.keys(out.results).length > 0;
      break;
    }
  }
  return out;
}

async function analyzeChunk(rawTexts) {
  const uniqueKeys = [];
  const seen = new Set();
  for (const item of Array.isArray(rawTexts) ? rawTexts : []) {
    const key = normalizeText(item);
    if (key.length < 3 || seen.has(key)) continue;
    seen.add(key);
    uniqueKeys.push(key);
  }

  if (uniqueKeys.length === 0) {
    const { health } = await getLocalState();
    return {
      ok: true,
      offline: false,
      results: {},
      mockMode: health.mockMode === true,
      fromApiCount: 0,
      fromCacheCount: 0,
    };
  }

  // Ensure mockMode/online state is known before reporting verdicts.
  let health = await checkHealth(false);
  const { textCache } = await getSessionState();
  const results = {};
  const toWait = [];
  const toFetch = [];
  let fromCacheCount = 0;

  for (const key of uniqueKeys) {
    if (Object.prototype.hasOwnProperty.call(textCache, key) && typeof textCache[key]?.ruleMatch === "boolean") {
      results[key] = textCache[key];
      fromCacheCount += 1;
    } else if (inFlightTexts.has(key)) {
      toWait.push([key, inFlightTexts.get(key)]);
    } else {
      toFetch.push(key);
    }
  }

  let fromApiCount = 0;
  let offline = false;
  let error = "";

  if (toFetch.length > 0) {
    let resolveBatch;
    // Fulfill with a tagged result. Unobserved per-key promises must never reject.
    const batchPromise = new Promise(resolve => { resolveBatch = resolve; });

    // Store per-key derived promises so other callers awaiting a subset resolve cleanly.
    toFetch.forEach((key, index) => {
      inFlightTexts.set(
        key,
        batchPromise.then(outcome => outcome.failed ? outcome : { verdict: outcome.list[index] })
      );
    });

    try {
      const res = await fetchWithTimeout(`${API_BASE}/analyze/batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texts: toFetch }),
      });

      if (!res.ok) {
        throw new Error(`The API returned an error (${res.status}).`);
      }

      const data = await res.json();
      if (!Array.isArray(data) || data.length !== toFetch.length) {
        throw new Error("Unexpected response format from /analyze/batch.");
      }

      const verdicts = data.map(toVerdict);
      resolveBatch({ list: verdicts });

      const cacheEntries = [];
      for (let i = 0; i < toFetch.length; i += 1) {
        const key = toFetch[i];
        results[key] = verdicts[i];
        cacheEntries.push([key, verdicts[i]]);
      }
      await cacheVerdicts(cacheEntries);
      fromApiCount = toFetch.length;

      if (!health.online) {
        health = await checkHealth(true);
      }
    } catch (err) {
      resolveBatch({ failed: true, error: err });
      offline = true;
      error =
        err?.name === "AbortError"
          ? "API request timed out. Check that uvicorn is running."
          : err instanceof TypeError
            ? "Can't reach the API at http://127.0.0.1:8000. Check that uvicorn is running."
            : err?.message || "Failed to analyze comments.";
      health = await saveHealth({
        online: false,
        mockMode: false,
        checkedAt: Date.now(),
        error,
      });
    } finally {
      for (const key of toFetch) {
        inFlightTexts.delete(key);
      }
    }
  }

  // Resolve any texts that were already in flight from an overlapping request.
  for (const [key, promise] of toWait) {
    try {
      const outcome = await promise;
      if (outcome.failed) throw outcome.error;
      const verdict = outcome.verdict;
      if (verdict) {
        results[key] = verdict;
        fromCacheCount += 1;
      }
    } catch (err) {
      offline = true;
      if (!error && err?.name === "AbortError") error = "Comment scan timed out. Refresh to retry.";
      if (!error) {
        error = "Can't reach the API at http://127.0.0.1:8000. Check that uvicorn is running.";
      }
    }
  }

  return {
    ok: !offline || Object.keys(results).length > 0,
    offline,
    error,
    results,
    mockMode: health.mockMode === true,
    fromApiCount,
    fromCacheCount,
  };
}

async function analyzeSingle(rawText) {
  const key = normalizeText(rawText);
  if (!key) {
    return { ok: false, offline: false, error: "Selected text is empty." };
  }

  let health = await checkHealth(false);
  const { textCache } = await getSessionState();

  if (Object.prototype.hasOwnProperty.call(textCache, key) && typeof textCache[key]?.ruleMatch === "boolean") {
    return {
      ok: true,
      offline: false,
      verdict: textCache[key],
      mockMode: health.mockMode === true,
      cached: true,
    };
  }

  try {
    const res = await fetchWithTimeout(`${API_BASE}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: key }),
    });
    if (!res.ok) {
      throw new Error(`The API returned an error (${res.status}).`);
    }
    const verdict = toVerdict(await res.json());
    await cacheVerdicts([[key, verdict]]);
    if (!health.online) {
      health = await checkHealth(true);
    }
    return {
      ok: true,
      offline: false,
      verdict,
      mockMode: health.mockMode === true,
      cached: false,
    };
  } catch (err) {
    const error =
      err?.name === "AbortError"
        ? "API request timed out. Check that uvicorn is running."
        : err instanceof TypeError
          ? "Can't reach the API at http://127.0.0.1:8000. Check that uvicorn is running."
          : err?.message || "Failed to analyze selection.";
    await saveHealth({
      online: false,
      mockMode: false,
      checkedAt: Date.now(),
      error,
    });
    return { ok: false, offline: true, error, mockMode: false };
  }
}

async function updateBadgeForTab(tabId, rawUrl) {
  if (typeof tabId !== "number" || tabId < 0) return;

  try {
    let url = rawUrl;
    if (!url) {
      const tab = await chrome.tabs.get(tabId);
      url = tab?.url;
    }
    const info = parseUrlInfo(url);
    const { enabled, enabledSites, health } = await getLocalState();
    const isActiveSite = Boolean(enabled && info?.supported && enabledSites.includes(info.origin));

    if (!isActiveSite) {
      await chrome.action.setBadgeText({ tabId, text: "" });
      return;
    }

    if (!health.online && health.checkedAt > 0) {
      await chrome.action.setBadgeBackgroundColor({ tabId, color: BADGE_COLORS.offline });
      if (chrome.action.setBadgeTextColor) {
        await chrome.action.setBadgeTextColor({ tabId, color: BADGE_COLORS.text });
      }
      await chrome.action.setBadgeText({ tabId, text: "!" });
      return;
    }

    const { tabStats } = await getSessionState();
    const stats = tabStats[String(tabId)];
    const flagged = stats?.flagged || 0;

    if (flagged > 0) {
      await chrome.action.setBadgeBackgroundColor({ tabId, color: BADGE_COLORS.flag });
      if (chrome.action.setBadgeTextColor) {
        await chrome.action.setBadgeTextColor({ tabId, color: BADGE_COLORS.text });
      }
      await chrome.action.setBadgeText({ tabId, text: flagged > 99 ? "99+" : String(flagged) });
    } else {
      await chrome.action.setBadgeText({ tabId, text: "" });
    }
  } catch {
    // Tab may have closed before badge update completed.
  }
}

async function refreshAllOpenTabBadges() {
  try {
    const tabs = await chrome.tabs.query({});
    await Promise.all(tabs.map((tab) => updateBadgeForTab(tab.id, tab.url)));
  } catch {
    // Ignore transient query errors.
  }
}

async function recordTabResults(tabId, origin, url, items, pageTitle = "") {
  if (typeof tabId !== "number" || !Array.isArray(items) || items.length === 0) {
    return emptyTabStats(origin, url);
  }

  const key = String(tabId);
  const alertsToPost = [];
  const updated = await withLock(async () => {
    const { tabStats } = await getSessionState();
    const current =
      tabStats[key] && tabStats[key].url === url
        ? tabStats[key]
        : emptyTabStats(origin, url);

    for (const item of items) {
      current.scanned += 1;
      if (item?.is_cyberbullying) {
        current.flagged += 1;
        const label = CATEGORIES.includes(item.primary_label) ? item.primary_label : "Insult";
        const severity = (item.severity || "MEDIUM").toUpperCase();
        const confidence = typeof item.confidence === "number" ? item.confidence : 0;
        const fullText = item.text || item.snippet || "";
        current.categories[label] = (current.categories[label] || 0) + 1;
        current.recentFlags.unshift({
          snippet: makeSnippet(fullText),
          ruleMatch: item.ruleMatch === true,
          label: item.primary_label || "Flagged",
          severity,
          confidence,
          time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        });
        alertsToPost.push({
          text: fullText,
          label: item.primary_label || label,
          severity,
          confidence,
          url,
          pageTitle: item.pageTitle || pageTitle || "",
          demo: typeof item.demo === "boolean" ? item.demo : undefined,
        });
      }
    }

    if (current.recentFlags.length > MAX_RECENT_FLAGS) {
      current.recentFlags = current.recentFlags.slice(0, MAX_RECENT_FLAGS);
    }

    tabStats[key] = current;
    await chrome.storage.session.set({ tabStats });
    return current;
  });

  await updateBadgeForTab(tabId, url);

  // Record every flagged comment as an alert (even when verdict came from cache).
  for (const alert of alertsToPost) {
    postAlertToApi(alert).catch(() => {});
  }

  return updated;
}

async function resetTabStats(tabId, origin = "", url = "") {
  if (typeof tabId !== "number") return;
  const key = String(tabId);
  await withLock(async () => {
    const { tabStats } = await getSessionState();
    tabStats[key] = emptyTabStats(origin, url);
    await chrome.storage.session.set({ tabStats });
  });
  await updateBadgeForTab(tabId, url);
}

async function syncContentScripts() {
  const { enabledSites } = await getLocalState();
  const patterns = new Set();

  for (const origin of enabledSites) {
    const info = parseUrlInfo(origin === "file://" ? "file:///" : origin);
    if (!info?.supported) continue;
    try {
      const hasPerm = await chrome.permissions.contains({ origins: [info.pattern] });
      if (hasPerm) {
        patterns.add(info.pattern);
      }
    } catch {
      // Ignore invalid patterns.
    }
  }

  try {
    const existing = await chrome.scripting.getRegisteredContentScripts({ ids: [CONTENT_SCRIPT_ID] });
    if (existing.length > 0) {
      await chrome.scripting.unregisterContentScripts({ ids: [CONTENT_SCRIPT_ID] });
    }
  } catch {
    // Script may not be registered yet.
  }

  if (patterns.size > 0) {
    try {
      await chrome.scripting.registerContentScripts([
        {
          id: CONTENT_SCRIPT_ID,
          matches: Array.from(patterns),
          js: ["content.js"],
          css: ["content.css"],
          runAt: "document_idle",
          persistAcrossSessions: true,
        },
      ]);
    } catch (err) {
      console.warn("SafeShield: failed to register content script", err);
    }
  }
}

async function injectIntoMatchingTabs(origin) {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    const info = parseUrlInfo(tab.url);
    if (!info?.supported || info.origin !== origin) continue;
    try {
      await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["content.css"] });
    } catch {
      // CSS might already be present or tab restricted.
    }
    try {
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
    } catch {
      // Tab may be restricted or still loading.
    }
    try {
      await chrome.tabs.sendMessage(tab.id, { type: "RIO_STATE_CHANGED" });
    } catch {
      // Ignore tabs without active receiver.
    }
    await updateBadgeForTab(tab.id, tab.url);
  }
}

async function notifyAllTabs(message) {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    try {
      await chrome.tabs.sendMessage(tab.id, message);
    } catch {
      // Tab does not have content script loaded.
    }
  }
}

async function enableSite(origin) {
  const info = parseUrlInfo(origin === "file://" ? "file:///" : origin);
  if (!info?.supported) {
    return { ok: false, error: info?.reason || "Unsupported site." };
  }

  const hasPerm = await chrome.permissions.contains({ origins: [info.pattern] });
  if (!hasPerm) {
    return { ok: false, error: "Site permission was not granted." };
  }

  const { enabledSites } = await getLocalState();
  if (!enabledSites.includes(info.origin)) {
    enabledSites.push(info.origin);
    await chrome.storage.local.set({ enabledSites });
  }

  await syncContentScripts();
  await injectIntoMatchingTabs(info.origin);
  return { ok: true, enabledSites };
}

async function disableSite(origin) {
  const { enabledSites } = await getLocalState();
  const nextSites = enabledSites.filter((site) => site !== origin);
  await chrome.storage.local.set({ enabledSites: nextSites });

  const info = parseUrlInfo(origin === "file://" ? "file:///" : origin);
  if (info?.supported) {
    const sharedPattern = nextSites.some((site) => {
      const other = parseUrlInfo(site === "file://" ? "file:///" : site);
      return other?.pattern === info.pattern;
    });

    // Clear badges and unblur comments on matching open tabs.
    const tabs = await chrome.tabs.query({});
    for (const tab of tabs) {
      const tabInfo = parseUrlInfo(tab.url);
      if (tabInfo?.origin !== origin) continue;
      try {
        await chrome.tabs.sendMessage(tab.id, { type: "RIO_STATE_CHANGED" });
      } catch {
        // Content script may not be loaded.
      }
      await resetTabStats(tab.id, tabInfo.origin, tab.url || "");
    }

    // Remove optional host permission when no other enabled site uses it.
    // Never attempt to remove the manifest's static API host permission pattern.
    const isApiHostPattern = info.pattern === "http://127.0.0.1/*";
    if (!sharedPattern && !isApiHostPattern) {
      try {
        await chrome.permissions.remove({ origins: [info.pattern] });
      } catch {
        // Optional permission may already be removed.
      }
    }
  }

  await syncContentScripts();
  await refreshAllOpenTabBadges();
  return { ok: true, enabledSites: nextSites };
}

async function setupContextMenu() {
  try {
    await chrome.contextMenus.removeAll();
  } catch {
    // Ignore errors if empty.
  }
  chrome.contextMenus.create({
    id: CONTEXT_MENU_ID,
    title: "Check with SafeShield",
    contexts: ["selection"],
  });
}

// Self-contained function injected into the active tab after a right-click
// "Check with RIO" action. Uses strictly textContent (never innerHTML).
function showRioSelectionToast(payload) {
  const existing = document.getElementById("rio-selection-toast");
  if (existing) existing.remove();

  // Register bundled Space Grotesk font on demand for the toast.
  if (payload.fontUrl && document.fonts) {
    const hasFont = Array.from(document.fonts).some((f) => f.family === "SafeShield Space Grotesk");
    if (!hasFont) {
      const face = new FontFace("SafeShield Space Grotesk", `url(${payload.fontUrl})`, {
        weight: "300 700",
        style: "normal",
      });
      face
        .load()
        .then((loaded) => document.fonts.add(loaded))
        .catch(() => {});
    }
  }

  const palette = {
    card: "#ffffff",
    ink: "#141821",
    muted: "#515b6e",
    divider: "#d5dbe6",
    accent: "#2456d6",
    sevHigh: "#c92a2a",
    sevMedium: "#d98200",
    sevLow: "#7a8394",
  };

  const rawSev = String(payload.severity || "LOW").toUpperCase();
  const sevWord = rawSev === "HIGH" ? "High" : rawSev === "MEDIUM" ? "Medium" : "Low";
  const sevColor =
    rawSev === "HIGH" ? palette.sevHigh : rawSev === "MEDIUM" ? palette.sevMedium : palette.sevLow;

  const toast = document.createElement("div");
  toast.id = "rio-selection-toast";
  toast.setAttribute("role", "status");
  toast.style.cssText = [
    "color-scheme: light",
    "position: fixed",
    "top: 18px",
    "right: 18px",
    "z-index: 2147483647",
    "width: 320px",
    "max-width: calc(100vw - 36px)",
    `background: ${palette.card}`,
    `color: ${palette.ink}`,
    `border: 1.5px solid ${palette.ink}`,
    "border-radius: 10px",
    "padding: 12px 14px",
    'font: 13px/1.45 "SafeShield Space Grotesk", "Space Grotesk", system-ui, -apple-system, sans-serif',
    "box-sizing: border-box",
  ].join(";");

  const header = document.createElement("div");
  header.style.cssText =
    "display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;";

  const titleWrap = document.createElement("div");
  titleWrap.style.cssText = "display:flex;align-items:center;gap:8px;flex-wrap:wrap;";

  const brand = document.createElement("strong");
  brand.textContent = "SafeShield";
  brand.style.cssText = `font-size:13px;font-weight:700;color:${palette.ink};`;
  titleWrap.appendChild(brand);

  const heading = document.createElement("strong");
  heading.textContent = payload.offline
    ? "API offline"
    : (payload.is_cyberbullying || payload.review)
      ? payload.primary_label
      : "Not cyberbullying";
  heading.style.cssText = `font-size:13px;font-weight:600;color:${payload.offline ? palette.sevHigh : palette.ink};`;
  titleWrap.appendChild(heading);

  if (payload.mockMode && !payload.offline) {
    const demo = document.createElement("span");
    demo.textContent = "Demo";
    demo.style.cssText = [
      "font-size:11px",
      "font-weight:600",
      "padding:1px 6px",
      "border-radius:4px",
      `border:1.5px solid ${palette.ink}`,
      `color:${palette.ink}`,
      `background:${palette.card}`,
    ].join(";");
    titleWrap.appendChild(demo);
  }

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.textContent = "\u00d7";
  closeBtn.setAttribute("aria-label", "Dismiss SafeShield notification");
  closeBtn.style.cssText = [
    `background:${palette.card}`,
    `border:1.5px solid ${palette.ink}`,
    "border-radius:6px",
    `color:${palette.ink}`,
    "font-size:14px",
    "line-height:1",
    "cursor:pointer",
    "padding:2px 6px",
  ].join(";");
  closeBtn.addEventListener("click", () => toast.remove());

  header.append(titleWrap, closeBtn);
  toast.appendChild(header);

  const body = document.createElement("div");
  body.style.cssText = `display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px;color:${palette.ink};margin-bottom:6px;`;
  if (payload.offline) {
    body.textContent =
      payload.error || "Can't reach http://127.0.0.1:8000. Check that uvicorn is running.";
  } else {
    const sevWrap = document.createElement("span");
    sevWrap.style.cssText = "display:inline-flex;align-items:center;gap:5px;font-weight:600;";
    const sq = document.createElement("span");
    sq.style.cssText = `width:8px;height:8px;display:inline-block;background:${sevColor};`;
    const sevLabel = document.createElement("span");
    sevLabel.textContent = sevWord;
    sevWrap.append(sq, sevLabel);

    const pct = Math.round((payload.confidence || 0) * 100);
    const meta = document.createElement("span");
    meta.style.cssText = `color:${palette.muted};font-size:12px;`;
    meta.textContent = (payload.ruleMatch ? "Rule match" : payload.review ? `Toxicity score: ${pct}%` : `Score: ${pct}%`) + (payload.cached ? " (cached)" : "");
    body.append(sevWrap, meta);
  }
  toast.appendChild(body);

  if (payload.snippet) {
    const quote = document.createElement("div");
    quote.textContent = `"${payload.snippet}"`;
    quote.style.cssText = [
      `color:${palette.muted}`,
      "font-size:12px",
      `border-left:1.5px solid ${palette.divider}`,
      "padding-left:8px",
      "overflow-wrap:anywhere",
    ].join(";");
    toast.appendChild(quote);
  }

  document.documentElement.appendChild(toast);

  let timer = setTimeout(() => toast.remove(), 10000);
  toast.addEventListener("mouseenter", () => clearTimeout(timer));
  toast.addEventListener("mouseleave", () => {
    clearTimeout(timer);
    timer = setTimeout(() => toast.remove(), 5000);
  });
}

// ── Extension Lifecycle Events ───────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(async () => {
  const existing = await chrome.storage.local.get(["enabled", "enabledSites"]);
  const defaults = {};
  if (typeof existing.enabled !== "boolean") defaults.enabled = false;
  if (!Array.isArray(existing.enabledSites)) defaults.enabledSites = [];
  if (Object.keys(defaults).length > 0) {
    await chrome.storage.local.set(defaults);
  }
  await setupContextMenu();
  await syncContentScripts();
  await checkHealth(true);
});

chrome.runtime.onStartup.addListener(async () => {
  await setupContextMenu();
  await syncContentScripts();
  await checkHealth(true);
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== CONTEXT_MENU_ID || !info.selectionText) return;

  const snippet = makeSnippet(info.selectionText, 120);
  const res = await analyzeSingle(info.selectionText);

  const payload = res.ok
    ? {
        offline: false,
        mockMode: res.mockMode === true,
        cached: res.cached === true,
        snippet,
        ...res.verdict,
      }
    : {
        offline: true,
        mockMode: false,
        snippet,
        error: res.error,
      };

  await chrome.storage.session.set({
    lastSelectionCheck: {
      ...payload,
      checkedAt: Date.now(),
    },
  });

  if (res.ok && res.verdict?.is_cyberbullying && (tab?.url || info.pageUrl)) {
    postAlertToApi({
      text: info.selectionText,
      label: res.verdict.primary_label,
      severity: res.verdict.severity,
      confidence: res.verdict.confidence,
      url: tab?.url || info.pageUrl,
      pageTitle: tab?.title || "",
      demo: res.mockMode === true,
    }).catch(() => {});
  }

  if (tab?.id >= 0) {
    try {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: showRioSelectionToast,
        args: [{ ...payload, fontUrl: chrome.runtime.getURL("fonts/SpaceGrotesk-Variable.ttf") }],
      });
    } catch {
      // Restricted pages (e.g. chrome://) can't be scripted; result is still saved for the popup.
    }
  }
});

chrome.tabs.onActivated.addListener(({ tabId }) => {
  updateBadgeForTab(tabId);
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  if (changeInfo.url) {
    const info = parseUrlInfo(changeInfo.url);
    await resetTabStats(tabId, info?.origin || "", changeInfo.url);
  } else if (changeInfo.status === "complete") {
    await updateBadgeForTab(tabId, tab?.url);
  }
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  const key = String(tabId);
  await withLock(async () => {
    const { tabStats } = await getSessionState();
    if (Object.prototype.hasOwnProperty.call(tabStats, key)) {
      delete tabStats[key];
      await chrome.storage.session.set({ tabStats });
    }
  });
});

// ── Message Router ───────────────────────────────────────────────────────────

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || typeof msg.type !== "string") return false;

  (async () => {
    switch (msg.type) {
      case "RIO_GET_HEALTH": {
        const health = await checkHealth(msg.force === true);
        return { ok: true, health };
      }

      case "RIO_ANALYZE_BATCH": {
        return await analyzeBatch(msg.texts);
      }

      case "RIO_ANALYZE_SINGLE": {
        return await analyzeSingle(msg.text);
      }

      case "RIO_RECORD_TAB_RESULTS": {
        const tabId = sender.tab?.id;
        const url = msg.url || sender.tab?.url || "";
        const pageTitle = msg.pageTitle || sender.tab?.title || "";
        const info = parseUrlInfo(url);
        const stats = await recordTabResults(tabId, info?.origin || "", url, msg.items, pageTitle);
        return { ok: true, stats };
      }

      case "RIO_RESET_TAB": {
        const tabId = sender.tab?.id;
        const url = msg.url || sender.tab?.url || "";
        const info = parseUrlInfo(url);
        await resetTabStats(tabId, info?.origin || "", url);
        return { ok: true };
      }

      case "RIO_GET_TAB_STATE": {
        const tabId = typeof msg.tabId === "number" ? msg.tabId : sender.tab?.id;
        const tabUrl = msg.url || sender.tab?.url || "";
        const urlInfo = parseUrlInfo(tabUrl);
        const local = await getLocalState();
        const health = await checkHealth(msg.forceHealth === true);
        const session = await getSessionState();
        const rawStats =
          typeof tabId === "number" ? session.tabStats[String(tabId)] : null;
        const stats =
          rawStats && (!tabUrl || rawStats.url === tabUrl)
            ? rawStats
            : emptyTabStats(urlInfo?.origin || "", tabUrl);

        let hasPermission = false;
        if (urlInfo?.supported) {
          try {
            hasPermission = await chrome.permissions.contains({ origins: [urlInfo.pattern] });
          } catch {
            hasPermission = false;
          }
        }

        return {
          ok: true,
          enabled: local.enabled,
          enabledSites: local.enabledSites,
          siteEnabled: Boolean(urlInfo?.supported && local.enabledSites.includes(urlInfo.origin)),
          hasPermission,
          urlInfo,
          health,
          stats,
          lastSelectionCheck: session.lastSelectionCheck,
        };
      }

      case "RIO_SET_ENABLED": {
        const enabled = msg.enabled === true;
        await chrome.storage.local.set({ enabled });
        await notifyAllTabs({ type: "RIO_STATE_CHANGED" });
        await refreshAllOpenTabBadges();
        return { ok: true, enabled };
      }

      case "RIO_ENABLE_SITE": {
        return await enableSite(msg.origin);
      }

      case "RIO_DISABLE_SITE": {
        return await disableSite(msg.origin);
      }

      case "RIO_REFRESH_TAB_BADGE": {
        await updateBadgeForTab(msg.tabId ?? sender.tab?.id, msg.url ?? sender.tab?.url);
        return { ok: true };
      }

      default:
        return { ok: false, error: "Unknown message type." };
    }
  })()
    .then(sendResponse)
    .catch((err) => {
      sendResponse({ ok: false, error: err?.message || "Background worker error." });
    });

  return true;
});
