"""دوال مساعدة لتحويل المدخلات وإدارة سجل العمليات المحلي (SQLite)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import CERTIFICATES_DIR, DB_PATH
from utils.validators import ValidationError, validate_file_extension, validate_file_size


def utc_now_iso() -> str:
    """إرجاع الوقت الحالي بصيغة ISO-8601 UTC."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_image_input(source: Any) -> tuple[bytes, str]:
    """
    توحيد مدخلات الصور (مسار ملف أو Path أو بايتات أو UploadedFile) إلى (bytes, filename).
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ValidationError(f"ملف الصورة غير موجود: {path.name}")
        validate_file_extension(path.name)
        data = path.read_bytes()
        validate_file_size(len(data))
        return data, path.name

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        validate_file_size(len(data))
        return data, "uploaded_image.png"

    if hasattr(source, "read"):
        filename = str(getattr(source, "name", "uploaded_image.png"))
        validate_file_extension(filename)
        pos = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if hasattr(source, "seek") and pos is not None:
            source.seek(pos)
        validate_file_size(len(data))
        return bytes(data), filename

    raise ValidationError("نوع مدخل الصورة غير مدعوم.")


def save_temp_image(data: bytes, suffix: str = ".png") -> Path:
    """حفظ بايتات صورة في ملف مؤقت وإرجاع مساره."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.flush()
    finally:
        tmp.close()
    return Path(tmp.name)


def init_audit_db(db_path: Path = DB_PATH) -> None:
    """إنشاء جداول سجل العمليات والشهادات المحلية في SQLite عند الحاجة."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS certificates (
                certificate_id TEXT PRIMARY KEY,
                document_name TEXT NOT NULL,
                document_type TEXT NOT NULL,
                issuer TEXT,
                issued_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                fiber_count INTEGER NOT NULL,
                algorithm_version TEXT NOT NULL,
                certificate_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                mode TEXT NOT NULL,
                certificate_id TEXT,
                signature_status TEXT,
                fingerprint_status TEXT,
                similarity_score REAL,
                decision TEXT,
                details TEXT
            )
            """
        )
        conn.commit()


def store_certificate_record(
    cert_doc: dict[str, Any],
    mode: str = "REAL",
    fiber_count: int = 0,
    save_json_file: bool = True,
    db_path: Path = DB_PATH,
    certs_dir: Path = CERTIFICATES_DIR,
) -> Path | None:
    """حفظ الشهادة الموقعة في قاعدة SQLite المحلية وملف JSON اختيارياً."""
    init_audit_db(db_path)
    payload = cert_doc["payload"]
    cert_id = payload["certificate_id"]
    cert_json = json.dumps(cert_doc, ensure_ascii=False, indent=2)

    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO certificates (
                certificate_id, document_name, document_type, issuer,
                issued_at, mode, fiber_count, algorithm_version, certificate_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cert_id,
                payload.get("document_name", ""),
                payload.get("document_type", ""),
                payload.get("issuer", ""),
                payload.get("issued_at", utc_now_iso()),
                mode,
                int(fiber_count),
                payload.get("algorithm_version", ""),
                cert_json,
            ),
        )
        conn.commit()

    if save_json_file:
        certs_dir.mkdir(parents=True, exist_ok=True)
        out = certs_dir / f"{cert_id}.json"
        out.write_text(cert_json, encoding="utf-8")
        return out
    return None


def fetch_certificate_by_id(cert_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    """استرجاع شهادة محفوظة محلياً بواسطة معرّفها."""
    if not db_path.exists():
        return None
    init_audit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        row = conn.execute(
            "SELECT certificate_json FROM certificates WHERE certificate_id = ?",
            (cert_id.strip(),),
        ).fetchone()
    if not row:
        return None
    return json.loads(row[0])


def log_audit_event(
    event_type: str,
    mode: str,
    certificate_id: str | None = None,
    signature_status: str | None = None,
    fingerprint_status: str | None = None,
    similarity_score: float | None = None,
    decision: str | None = None,
    details: str = "",
    db_path: Path = DB_PATH,
) -> None:
    """إضافة سجل عملية إلى قاعدة SQLite المحلية."""
    init_audit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO audit_logs (
                timestamp, event_type, mode, certificate_id,
                signature_status, fingerprint_status, similarity_score, decision, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now_iso(),
                event_type,
                mode,
                certificate_id,
                signature_status,
                fingerprint_status,
                similarity_score,
                decision,
                details,
            ),
        )
        conn.commit()


def get_audit_logs(limit: int = 100, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """قراءة آخر سجلات العمليات من قاعدة SQLite المحلية."""
    if not db_path.exists():
        return []
    init_audit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(r) for r in rows]


def get_dashboard_metrics(db_path: Path = DB_PATH) -> dict[str, Any]:
    """حساب مؤشرات حقيقية للوحة التحكم من قاعدة SQLite (دون أرقام وهمية)."""
    if not db_path.exists():
        return {
            "total_certificates": 0,
            "total_verifications": 0,
            "total_analyses": 0,
            "demo_events": 0,
            "real_events": 0,
            "last_event_time": None,
        }
    init_audit_db(db_path)
    with sqlite3.connect(str(db_path)) as conn:
        total_certs = conn.execute("SELECT COUNT(*) FROM certificates").fetchone()[0]
        total_ver = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE event_type = 'verify'"
        ).fetchone()[0]
        total_ana = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE event_type = 'analyze'"
        ).fetchone()[0]
        demo_ev = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE mode = 'DEMO'"
        ).fetchone()[0]
        real_ev = conn.execute(
            "SELECT COUNT(*) FROM audit_logs WHERE mode = 'REAL'"
        ).fetchone()[0]
        last_ts = conn.execute(
            "SELECT timestamp FROM audit_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return {
        "total_certificates": int(total_certs),
        "total_verifications": int(total_ver),
        "total_analyses": int(total_ana),
        "demo_events": int(demo_ev),
        "real_events": int(real_ev),
        "last_event_time": last_ts[0] if last_ts else None,
    }
