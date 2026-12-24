
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

# --- [AGENT LAYER EDIT] Use centralized DATABASE_PATH from shared config ---
try:
    from agents.config import DATABASE_PATH
    DB_PATH = DATABASE_PATH
except ImportError:
    DB_PATH = Path(__file__).resolve().parent / "rio_database.db"
# ---------------------------------------------------------------------------

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}


def sanitize_page_url(raw_url: str) -> str:
    """
    Removes query strings and #fragments from a URL.
    For YouTube /watch pages, keeps only the `v` query parameter.
    """
    if not raw_url or not isinstance(raw_url, str):
        return ""
    raw = raw_url.strip()
    if not raw:
        return ""

    parsed = urlsplit(raw)
    if not parsed.scheme:
        return raw.split("#", 1)[0].split("?", 1)[0]

    host = (parsed.hostname or "").lower()
    is_youtube_watch = host in _YOUTUBE_HOSTS and parsed.path.rstrip("/") == "/watch"

    query = ""
    if is_youtube_watch and parsed.query:
        video_ids = parse_qs(parsed.query, keep_blank_values=False).get("v")
        if video_ids and video_ids[0].strip():
            query = urlencode({"v": video_ids[0].strip()})

    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, query, ""))


def create_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            comment TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            label TEXT NOT NULL,
            severity TEXT NOT NULL,
            confidence REAL NOT NULL,
            site TEXT NOT NULL,
            page_url TEXT NOT NULL,
            page_title TEXT NOT NULL DEFAULT '',
            demo INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            UNIQUE(text, page_url)
        )
    """)

    conn.commit()
    conn.close()


def save_analysis(comment, prediction, confidence):
    create_database()
    clean_comment = str(comment).strip()
    if not clean_comment:
        return

    conn = sqlite3.connect(DB_PATH, isolation_level=None)
    try:
        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")
        cursor.execute(
            """
            SELECT id, prediction FROM analysis_history
            WHERE TRIM(comment) = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (clean_comment,),
        )
        latest = cursor.fetchone()
        if latest and latest[1] == prediction:
            cursor.execute("COMMIT")
            return

        cursor.execute(
            """
            INSERT INTO analysis_history
            (comment, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                clean_comment,
                prediction,
                confidence,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        cursor.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def get_analysis_history():
    create_database()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, comment, prediction, confidence, created_at
        FROM analysis_history
        WHERE id IN (
            SELECT MAX(id)
            FROM analysis_history
            GROUP BY TRIM(comment)
        )
        ORDER BY id DESC
    """)

    records = cursor.fetchall()
    conn.close()

    return records


def _row_to_alert(row) -> Dict[str, Any]:
    return {
        "id": row[0],
        "text": row[1],
        "label": row[2],
        "severity": row[3],
        "confidence": float(row[4]) if row[4] is not None else 0.0,
        "site": row[5],
        "page_url": row[6],
        "page_title": row[7] or "",
        "demo": bool(row[8]),
        "created_at": row[9],
    }


def save_alert(
    text: str,
    label: str,
    severity: str,
    confidence: float,
    site: str,
    page_url: str,
    page_title: str = "",
    demo: bool = False,
) -> Dict[str, Any]:
    create_database()
    clean_text = " ".join(str(text).split()).strip()
    clean_url = sanitize_page_url(page_url)
    clean_site = str(site).strip()
    clean_label = str(label).strip()
    clean_severity = str(severity).strip().upper()
    clean_title = str(page_title or "").strip()
    clean_confidence = max(0.0, min(1.0, float(confidence)))
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT OR IGNORE INTO alerts
        (text, label, severity, confidence, site, page_url, page_title, demo, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            clean_text,
            clean_label,
            clean_severity,
            clean_confidence,
            clean_site,
            clean_url,
            clean_title,
            1 if demo else 0,
            created_at,
        ),
    )
    created = cursor.rowcount > 0
    conn.commit()

    cursor.execute(
        """
        SELECT id, text, label, severity, confidence, site, page_url, page_title, demo, created_at
        FROM alerts
        WHERE text = ? AND page_url = ?
        """,
        (clean_text, clean_url),
    )
    row = cursor.fetchone()
    conn.close()

    alert = _row_to_alert(row)
    alert["created"] = created
    return alert


def get_alerts(
    site: Optional[str] = None,
    label: Optional[str] = None,
    severity: Optional[str] = None,
) -> Dict[str, Any]:
    create_database()
    clauses: List[str] = []
    params: List[Any] = []

    if site and site.strip():
        clauses.append("site = ?")
        params.append(site.strip())
    if label and label.strip():
        clauses.append("label = ?")
        params.append(label.strip())
    if severity and severity.strip():
        clauses.append("UPPER(severity) = ?")
        params.append(severity.strip().upper())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        f"""
        SELECT id, text, label, severity, confidence, site, page_url, page_title, demo, created_at
        FROM alerts
        {where_sql}
        ORDER BY id DESC
        """,
        params,
    )
    alerts = [_row_to_alert(row) for row in cursor.fetchall()]

    cursor.execute("SELECT DISTINCT site FROM alerts ORDER BY site ASC")
    sites = [row[0] for row in cursor.fetchall()]

    conn.close()
    return {"count": len(alerts), "alerts": alerts, "sites": sites}
