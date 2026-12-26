# SafeShield Chrome Extension (Manifest V3)

Browser extension for **SafeShield** (powered by the local RIO cyberbullying detection backend).
Connects directly to the local FastAPI service at `http://127.0.0.1:8000`
and matches the visual style of `frontend/src`.

## Features

- **Service-worker API client** (`background.js`): handles all `GET /health`,
  `POST /analyze`, and `POST /analyze/batch` requests.
- **Opt-in per site, off by default**: requests optional host permission per site
  only when you click **Enable** in the popup.
- **Visible comment scanning**: scans comments currently in view and comments loaded
  while scrolling using `IntersectionObserver` + debounced `MutationObserver`.
- **Safe blurring UI**: flagged comments are blurred with their label, severity
  (`LOW` / `MEDIUM` / `HIGH`), confidence percentage, and a **Show / Hide** button.
  All text is inserted via `textContent` (never `innerHTML`).
- **Batching & session deduplication**: requests are debounced and batched (up to 20
  unique comments per `/analyze/batch` call), and the same normalized text is never
  sent twice in a browser session (`chrome.storage.session` cache).
- **Toolbar badge**: displays the number of flagged comments on the current tab
  (or `!` if the API is offline on an enabled site).
- **Popup dashboard**: global on/off switch, per-site enable/disable, scanned and
  flagged counts, category breakdown (`Threat`, `Hate Speech`, `Harassment`, `Insult`),
  recent flags, last right-click selection check, **Demo mode** / **API offline**
  notices, and a link to `http://localhost:5173`.
- **Right-click check**: highlight any text → right-click → **Check with SafeShield**.
- **Privacy guardrails**: never reads `<input>`, `<textarea>`, `<select>`,
  `[type="password"]`, `[contenteditable]`, forms, or `[data-private]` elements.

## Load the Extension Unpacked

1. **Start the SafeShield API** from the repository root:
   ```powershell
   uvicorn api.main:app --reload --port 8000
   ```
   *(Optional)* Start the web dashboard in another terminal:
   ```powershell
   cd frontend
   npm run dev
   ```
   When no trained model weights are present locally, the API reports
   `mock_mode_active: true` and the extension displays **Demo mode**.

2. **Open Chrome Extensions**:
   Navigate to `chrome://extensions`.

3. **Enable Developer mode** using the toggle in the top-right corner.

4. Click **Load unpacked** and select this folder:
   ```text
   extension/
   ```

5. *(Optional)* Pin **SafeShield** to the toolbar so you can see
   the flagged-count badge.

## Test with the Local Sample Page

**Option A — Recommended (HTTP server):**

```powershell
python -m http.server 5500 --directory extension
```

Open `http://127.0.0.1:5500/test-page.html` in Chrome.

**Option B — Direct `file://` URL:**

1. On `chrome://extensions`, click **Details** on SafeShield.
2. Turn on **Allow access to file URLs**.
3. Open `extension/test-page.html` in Chrome.

### What to verify on `test-page.html`

1. Open the SafeShield popup, confirm **Protection** starts **Off**, turn it **On**, and
   click **Enable** for the test site (approve the browser permission prompt).
2. Confirm toxic sample comments are blurred with label, severity, confidence, and a
   **Show** button that toggles to **Hide**.
3. Confirm the duplicate comment is blurred in **both** places while only sent once
   in a session (check uvicorn logs for `/analyze/batch`).
4. Scroll down to load the dynamic comment batches and verify they are scanned and
   counted in the badge and popup.
5. Check the **Privacy check** section: none of the inputs, password fields,
   textarea, contenteditable draft, or `data-private` note should be blurred.
6. Select any text on the page, right-click, and click **Check with SafeShield**.
7. Stop `uvicorn` and click **Retry** in the popup to verify the clear **API offline**
   message and `!` toolbar badge.

## Files

- `manifest.json` — Manifest V3 configuration (least-privilege optional host permissions)
- `background.js` — Service worker (API client, session cache, tab stats, badge, context menu)
- `content.js` / `content.css` — Visible comment scanner and blur/warning overlay
- `popup.html` / `popup.css` / `popup.js` — Popup UI matching `frontend/src/App.css`
- `test-page.html` / `test-page.css` / `test-page.js` — Local synthetic test page
- `icons/` — 16×16, 48×48, and 128×128 extension icons

## Reused from teammate prototype (`origin/browser-extension:RIO-Extension.zip`)

- Manifest V3 popup/service-worker/content-script split
- YouTube comment selectors (`ytd-comment-view-model #content-text`, `ytd-comment-renderer #content-text`)
- Safe `textContent`-only DOM construction, `WeakMap` + `generation` staleness guard
- Off-by-default preference in `chrome.storage.local`
- Blur filter + Reveal/Show toggle warning bar + active status pill pattern
