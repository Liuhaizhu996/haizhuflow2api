"""Thread-safe SQLite persistence for OpenAI-compatible proxy jobs."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, cast

JobKind = Literal["image", "video"]
JobOrder = Literal["asc", "desc"]
JobStatus = Literal["queued", "in_progress", "completed", "failed"]
JsonObject = dict[str, object]

DEFAULT_DB_PATH = Path("openai_proxy.db")
_KINDS: frozenset[str] = frozenset(("image", "video"))
_STATUSES: frozenset[str] = frozenset(("queued", "in_progress", "completed", "failed"))
_TERMINAL_STATUSES: frozenset[str] = frozenset(("completed", "failed"))


@dataclass(frozen=True, slots=True)
class JobRecord:
    id: str
    kind: JobKind
    status: JobStatus
    model: str
    progress: int
    request: JsonObject
    result: JsonObject | None
    error: JsonObject | None
    created_at: int
    updated_at: int
    completed_at: int | None


def _now() -> int:
    return int(time.time())


def _encode_json(value: Mapping[str, object]) -> str:
    materialized = dict(value)
    try:
        encoded = json.dumps(
            materialized,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("value must be a valid JSON object") from exc
    # Round-trip once so custom Mapping implementations cannot return a non-object root.
    decoded: object = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise ValueError("value must be a valid JSON object")
    return encoded


def _decode_json(value: str | None) -> JsonObject | None:
    if value is None:
        return None
    try:
        decoded: object = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("stored job JSON is invalid") from exc
    if not isinstance(decoded, dict):
        raise ValueError("stored job JSON is not an object")
    decoded_dict = cast("dict[object, object]", decoded)
    if not all(isinstance(key, str) for key in decoded_dict):
        raise ValueError("stored job JSON has a non-string key")
    return cast("JsonObject", decoded_dict)


class JobStore:
    """Own one SQLite connection and serialize its use across caller threads."""

    def __init__(self, path: Path | str = DEFAULT_DB_PATH) -> None:
        raw_path = str(path)
        if raw_path != ":memory:":
            resolved_path = Path(raw_path).expanduser().resolve()
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path = str(resolved_path)
            self.path = resolved_path
        else:
            self.path = Path(":memory:")
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            raw_path,
            isolation_level=None,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure()
        self._create_schema()

    def _configure(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            self._conn.execute("PRAGMA busy_timeout = 30000")

    def _create_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('image', 'video')),
                    status TEXT NOT NULL
                        CHECK(status IN ('queued', 'in_progress', 'completed', 'failed')),
                    model TEXT NOT NULL,
                    progress INTEGER NOT NULL CHECK(progress BETWEEN 0 AND 100),
                    request_json TEXT NOT NULL,
                    result_json TEXT,
                    error_json TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    completed_at INTEGER
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_kind_status_created "
                "ON jobs(kind, status, created_at DESC)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_kind_created_id "
                "ON jobs(kind, created_at DESC, id DESC)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_kind_status_created_id "
                "ON jobs(kind, status, created_at DESC, id DESC)"
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.close()
            self._closed = True

    def create(
        self,
        *,
        kind: JobKind,
        model: str,
        request: Mapping[str, object],
        job_id: str | None = None,
    ) -> JobRecord:
        """Insert a queued job, generating an OpenAI-style id when omitted."""
        self._validate_kind(kind)
        if not model.strip():
            raise ValueError("model must not be blank")
        resolved_id = job_id or f"{kind}_{uuid.uuid4().hex}"
        if not resolved_id.strip():
            raise ValueError("job_id must not be blank")
        request_json = _encode_json(request)
        now = _now()
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO jobs(
                        id, kind, status, model, progress, request_json,
                        result_json, error_json, created_at, updated_at, completed_at
                    ) VALUES (?, ?, 'queued', ?, 0, ?, NULL, NULL, ?, ?, NULL)
                    """,
                    (resolved_id, kind, model, request_json, now, now),
                )
            except sqlite3.IntegrityError as exc:
                if self._get_unlocked(resolved_id) is not None:
                    raise ValueError(f"job {resolved_id!r} already exists") from exc
                raise ValueError(f"could not create job {resolved_id!r}: {exc}") from exc
            record = self._get_unlocked(resolved_id)
        assert record is not None
        return record

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._get_unlocked(job_id)

    def _get_unlocked(self, job_id: str) -> JobRecord | None:
        row = self._conn.execute(
            """
            SELECT id, kind, status, model, progress, request_json, result_json,
                   error_json, created_at, updated_at, completed_at
            FROM jobs WHERE id = ?
            """,
            (job_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: int | None = None,
        result: Mapping[str, object] | None = None,
        error: Mapping[str, object] | None = None,
    ) -> JobRecord:
        """Atomically update supplied job fields and return the new record."""
        if status is not None:
            self._validate_status(status)
        if progress is not None and (isinstance(progress, bool) or not 0 <= progress <= 100):
            raise ValueError("progress must be an integer between 0 and 100")
        assignments: list[str] = []
        values: list[object] = []
        if status is not None:
            assignments.append("status = ?")
            values.append(status)
        if progress is not None:
            assignments.append("progress = ?")
            values.append(progress)
        if result is not None:
            assignments.append("result_json = ?")
            values.append(_encode_json(result))
        if error is not None:
            assignments.append("error_json = ?")
            values.append(_encode_json(error))
        now = _now()
        if status == "completed":
            assignments.append("progress = 100")
        if status in _TERMINAL_STATUSES:
            assignments.append("completed_at = ?")
            values.append(now)
        assignments.append("updated_at = ?")
        values.append(now)
        values.append(job_id)
        with self._lock:
            cursor = self._conn.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE id = ?",  # noqa: S608
                values,
            )
            if cursor.rowcount == 0:
                raise KeyError(job_id)
            record = self._get_unlocked(job_id)
        assert record is not None
        return record

    def list(
        self,
        *,
        kind: JobKind | None = None,
        status: JobStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[JobRecord]:
        """List newest jobs first with optional exact kind/status filters."""
        if kind is not None:
            self._validate_kind(kind)
        if status is not None:
            self._validate_status(status)
        if isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if isinstance(offset, bool) or offset < 0:
            raise ValueError("offset must be non-negative")
        predicates: list[str] = []
        values: list[object] = []
        if kind is not None:
            predicates.append("kind = ?")
            values.append(kind)
        if status is not None:
            predicates.append("status = ?")
            values.append(status)
        where = f" WHERE {' AND '.join(predicates)}" if predicates else ""
        values.extend((limit, offset))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, kind, status, model, progress, request_json, result_json, "
                "error_json, created_at, updated_at, completed_at FROM jobs"
                f"{where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                values,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def list_jobs(
        self,
        *,
        kind: JobKind | None = None,
        status: JobStatus | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[JobRecord]:
        """Named alias for callers that avoid the method name ``list``."""
        return self.list(kind=kind, status=status, limit=limit, offset=offset)

    def page(
        self,
        *,
        kind: JobKind,
        status: JobStatus | None = None,
        limit: int = 100,
        order: JobOrder = "desc",
        after: str | None = None,
    ) -> tuple[list[JobRecord], bool]:
        """Return a stable keyset page and whether another page is available.

        ``after`` is exclusive and must identify a record in the requested
        kind/status view. A missing or out-of-view cursor returns an empty page.
        Jobs are ordered by the unique ``(created_at, id)`` tuple so records with
        the same second-resolution timestamp paginate deterministically.
        """
        self._validate_kind(kind)
        if status is not None:
            self._validate_status(status)
        if isinstance(limit, bool) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if order not in ("asc", "desc"):
            raise ValueError("order must be 'asc' or 'desc'")

        predicates = ["kind = ?"]
        values: list[object] = [kind]
        if status is not None:
            predicates.append("status = ?")
            values.append(status)

        direction = "ASC" if order == "asc" else "DESC"
        comparator = ">" if order == "asc" else "<"
        with self._lock:
            if after is not None:
                cursor_predicates = [*predicates, "id = ?"]
                cursor_values = [*values, after]
                cursor = self._conn.execute(
                    f"SELECT created_at, id FROM jobs WHERE {' AND '.join(cursor_predicates)}",  # noqa: S608
                    cursor_values,
                ).fetchone()
                if cursor is None:
                    return [], False
                predicates.append(
                    f"(created_at {comparator} ? OR (created_at = ? AND id {comparator} ?))"
                )
                values.extend((cursor["created_at"], cursor["created_at"], cursor["id"]))

            values.append(limit + 1)
            rows = self._conn.execute(
                "SELECT id, kind, status, model, progress, request_json, result_json, "
                "error_json, created_at, updated_at, completed_at FROM jobs "
                f"WHERE {' AND '.join(predicates)} "
                f"ORDER BY created_at {direction}, id {direction} LIMIT ?",  # noqa: S608
                values,
            ).fetchall()

        has_more = len(rows) > limit
        return [self._row_to_record(row) for row in rows[:limit]], has_more

    def find_by_idempotency_key(
        self,
        *,
        kind: JobKind,
        key_hash: str,
    ) -> JobRecord | None:
        """Find the newest job carrying a hashed idempotency key."""
        self._validate_kind(kind)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, kind, status, model, progress, request_json, result_json,
                       error_json, created_at, updated_at, completed_at
                FROM jobs WHERE kind = ? ORDER BY created_at DESC, id DESC
                """,
                (kind,),
            ).fetchall()
        for row in rows:
            record = self._row_to_record(row)
            if record.request.get("idempotency_key_hash") == key_hash:
                return record
        return None

    def delete(self, job_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cursor.rowcount > 0

    def mark_interrupted(self) -> int:
        """Fail jobs that cannot be resumed after the proxy process restarts."""
        now = _now()
        error_json = _encode_json(
            {
                "message": "The proxy restarted before this job completed.",
                "type": "server_error",
                "param": None,
                "code": "server_restart",
            }
        )
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', error_json = ?, updated_at = ?, completed_at = ?
                WHERE status IN ('queued', 'in_progress')
                """,
                (error_json, now, now),
            )
            return cursor.rowcount

    @staticmethod
    def _validate_kind(kind: str) -> None:
        if kind not in _KINDS:
            raise ValueError(f"unsupported job kind {kind!r}")

    @staticmethod
    def _validate_status(status: str) -> None:
        if status not in _STATUSES:
            raise ValueError(f"unsupported job status {status!r}")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        request = _decode_json(cast("str", row["request_json"]))
        assert request is not None
        return JobRecord(
            id=cast("str", row["id"]),
            kind=cast("JobKind", row["kind"]),
            status=cast("JobStatus", row["status"]),
            model=cast("str", row["model"]),
            progress=int(row["progress"]),
            request=request,
            result=_decode_json(cast("str | None", row["result_json"])),
            error=_decode_json(cast("str | None", row["error_json"])),
            created_at=int(row["created_at"]),
            updated_at=int(row["updated_at"]),
            completed_at=(int(row["completed_at"]) if row["completed_at"] is not None else None),
        )


__all__ = [
    "DEFAULT_DB_PATH",
    "JobKind",
    "JobOrder",
    "JobRecord",
    "JobStatus",
    "JobStore",
    "JsonObject",
]
