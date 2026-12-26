export const API_BASE = "http://127.0.0.1:8000";

export const CATEGORIES = ["Threat", "Hate Speech", "Harassment", "Insult"];
export const SEVERITIES = ["HIGH", "MEDIUM", "LOW"];

export async function request(path, options) {
  const res = await fetch(API_BASE + path, options);
  if (!res.ok) {
    throw new Error(`The API returned an error (${res.status}).`);
  }
  return res.json();
}

export function fetchHealth() {
  return request("/health");
}

export function analyzeComment(text) {
  return request("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
}

export function fetchHistory() {
  return request("/history");
}

export function fetchAlerts({ site = "", label = "", severity = "" } = {}) {
  const params = new URLSearchParams();
  if (site) params.set("site", site);
  if (label) params.set("label", label);
  if (severity) params.set("severity", severity);
  const qs = params.toString();
  return request(`/alerts${qs ? `?${qs}` : ""}`);
}

export function errorMessage(err) {
  return err instanceof TypeError
    ? "Can't reach the API at http://127.0.0.1:8000. Check that uvicorn is running."
    : err?.message || "Unexpected error communicating with the API.";
}
