"""SQLite-backed job and duplicate-prevention store."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_source_fingerprint(source_type: str, source_value: str) -> str:
    """Compute a deterministic fingerprint for duplicate processing prevention."""
    normalized = f"{source_type}:{source_value.strip()}"
    if source_type == "local":
        path = Path(source_value)
        if path.is_file():
            stat = path.stat()
            normalized = f"local:{path.resolve()}:{stat.st_size}:{int(stat.st_mtime)}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


class JobStore:
    """Thread-safe SQLite repository for pipeline jobs and published clip records."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_value TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_jobs_fingerprint
                ON jobs(fingerprint)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS publish_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT,
                    clip_path TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    status TEXT NOT NULL,
                    published_url TEXT,
                    response_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def find_completed_by_fingerprint(self, fingerprint: str) -> dict[str, Any] | None:
        """Return the most recent completed job matching a source fingerprint."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE fingerprint = ? AND status = 'completed'
                ORDER BY created_at DESC LIMIT 1
                """,
                (fingerprint,),
            ).fetchone()
            return self._row_to_job(row) if row else None

    def find_active_by_fingerprint(self, fingerprint: str) -> dict[str, Any] | None:
        """Return an in-progress/queued job matching a source fingerprint."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE fingerprint = ? AND status IN ('queued', 'running')
                ORDER BY created_at DESC LIMIT 1
                """,
                (fingerprint,),
            ).fetchone()
            return self._row_to_job(row) if row else None

    def create_job(
        self,
        job_id: str,
        fingerprint: str,
        source_type: str,
        source_value: str,
    ) -> dict[str, Any]:
        """Insert a new queued job."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, fingerprint, source_type, source_value,
                    status, stage, progress, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'queued', 'initialized', 0, ?, ?)
                """,
                (job_id, fingerprint, source_type, source_value, now, now),
            )
        return self.get_job(job_id)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: int | None = None,
        result: dict[str, Any] | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any] | None:
        """Update job progress, status, result, or error."""
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [_utc_now()]

        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if stage is not None:
            fields.append("stage = ?")
            values.append(stage)
        if progress is not None:
            fields.append("progress = ?")
            values.append(max(0, min(100, int(progress))))
        if result is not None:
            fields.append("result_json = ?")
            values.append(json.dumps(result, ensure_ascii=False))
        if error_message is not None:
            fields.append("error_message = ?")
            values.append(error_message)

        values.append(job_id)
        with self._connect() as conn:
            conn.execute(
                f"UPDATE jobs SET {', '.join(fields)} WHERE job_id = ?",
                values,
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        """Fetch a single job by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent jobs ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def record_publish(
        self,
        *,
        job_id: str | None,
        clip_path: str,
        platform: str,
        status: str,
        published_url: str | None = None,
        response: dict[str, Any] | None = None,
    ) -> None:
        """Persist a social media upload or dry-run record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO publish_history (
                    job_id, clip_path, platform, status,
                    published_url, response_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    clip_path,
                    platform,
                    status,
                    published_url,
                    json.dumps(response, ensure_ascii=False) if response else None,
                    _utc_now(),
                ),
            )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        result = None
        if row["result_json"]:
            result = json.loads(row["result_json"])
        return {
            "job_id": row["job_id"],
            "fingerprint": row["fingerprint"],
            "source_type": row["source_type"],
            "source_value": row["source_value"],
            "status": row["status"],
            "stage": row["stage"],
            "progress": row["progress"],
            "result": result,
            "error_message": row["error_message"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
