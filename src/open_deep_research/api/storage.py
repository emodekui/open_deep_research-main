"""SQLite persistence and full-text retrieval for the research assistant."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path(
    os.environ.get("ASSISTANT_DB_PATH", PROJECT_ROOT / "data" / "assistant.sqlite3")
)
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_LATIN = re.compile(r"[a-z0-9_]{2,}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER,
                content TEXT NOT NULL,
                UNIQUE(document_id, chunk_index)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                document_id UNINDEXED,
                search_text,
                tokenize='unicode61'
            );
            CREATE TABLE IF NOT EXISTS attachment_index_identity (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                namespace TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attachment_index_jobs (
                document_id INTEGER PRIMARY KEY,
                action TEXT NOT NULL CHECK (action IN ('index', 'delete')),
                status TEXT NOT NULL CHECK (status IN ('pending', 'indexing', 'ready', 'failed')),
                attempts INTEGER NOT NULL DEFAULT 0,
                available_at REAL NOT NULL DEFAULT 0,
                lease_token TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_attachment_index_jobs_due
                ON attachment_index_jobs(available_at, document_id) WHERE status != 'ready';
            CREATE TABLE IF NOT EXISTS research_tasks (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                document_ids TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                report TEXT,
                sources_json TEXT NOT NULL DEFAULT '[]',
                warnings_json TEXT NOT NULL DEFAULT '[]',
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS research_task_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL REFERENCES research_tasks(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                detail TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_task_events_task_id
                ON research_task_events(task_id, id);
            """
        )
        connection.execute(
            "INSERT OR IGNORE INTO attachment_index_identity(id, namespace) VALUES (1, ?)",
            (str(uuid.uuid4()),),
        )


def _search_terms(text: str) -> list[str]:
    lowered = text.lower()
    terms = _LATIN.findall(_CJK.sub(" ", lowered))
    for match in _CJK.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            terms.append(run)
        else:
            terms.extend(run[index : index + 2] for index in range(len(run) - 1))
    return list(dict.fromkeys(terms))


def _fts_text(text: str) -> str:
    return " ".join(_search_terms(text))


def index_document(
    filename: str,
    media_type: str,
    size_bytes: int,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    with connect() as connection:
        cursor = connection.execute(
            "INSERT INTO documents(filename, media_type, size_bytes, created_at) VALUES (?, ?, ?, ?)",
            (filename, media_type, size_bytes, _now()),
        )
        document_id = int(cursor.lastrowid)
        for index, chunk in enumerate(chunks):
            result = connection.execute(
                "INSERT INTO chunks(document_id, chunk_index, page_number, content) VALUES (?, ?, ?, ?)",
                (document_id, index, chunk.get("page_number"), chunk["content"]),
            )
            connection.execute(
                "INSERT INTO chunks_fts(chunk_id, document_id, search_text) VALUES (?, ?, ?)",
                (str(result.lastrowid), str(document_id), _fts_text(chunk["content"])),
            )
        connection.execute(
            "INSERT INTO attachment_index_jobs(document_id, action, status) VALUES (?, 'index', 'pending')",
            (document_id,),
        )
        return get_document(document_id, connection)


def get_document(document_id: int, connection: sqlite3.Connection | None = None) -> dict[str, Any] | None:
    if connection is not None:
        row = connection.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return dict(row) if row else None
    with connect() as own_connection:
        return get_document(document_id, own_connection)


def list_documents() -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            """SELECT d.*, COUNT(c.id) AS chunk_count, COALESCE(j.status, 'pending') AS vector_status
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               LEFT JOIN attachment_index_jobs j ON j.document_id = d.id
               GROUP BY d.id ORDER BY d.created_at DESC"""
        ).fetchall()
        return [dict(row) for row in rows]


def documents_exist(document_ids: list[int]) -> bool:
    if not document_ids:
        return True
    placeholders = ",".join("?" for _ in document_ids)
    with connect() as connection:
        count = connection.execute(
            f"SELECT COUNT(*) FROM documents WHERE id IN ({placeholders})", document_ids
        ).fetchone()[0]
        return count == len(set(document_ids))


def delete_document(document_id: int) -> bool:
    with connect() as connection:
        connection.execute("DELETE FROM chunks_fts WHERE document_id = ?", (str(document_id),))
        result = connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        if result.rowcount:
            connection.execute(
                """DELETE FROM attachment_index_jobs WHERE document_id = ? AND action = 'index'
                   AND status = 'pending' AND attempts = 0""",
                (document_id,),
            )
            # Keep an active writer's lease until it finishes, then remove its vectors.
            connection.execute(
                """UPDATE attachment_index_jobs SET action = 'delete', attempts = 0,
                   status = CASE WHEN lease_token IS NULL THEN 'pending' ELSE 'indexing' END,
                   available_at = CASE WHEN lease_token IS NULL THEN 0 ELSE available_at END
                   WHERE document_id = ?""",
                (document_id,),
            )
        return result.rowcount > 0


def vector_namespace() -> str:
    with connect() as connection:
        return connection.execute("SELECT namespace FROM attachment_index_identity WHERE id = 1").fetchone()[0]


def enqueue_existing_documents() -> None:
    with connect() as connection:
        connection.execute(
            """INSERT OR IGNORE INTO attachment_index_jobs(document_id, action, status)
               SELECT id, 'index', 'pending' FROM documents"""
        )


def vector_index_statuses(document_ids: list[int]) -> dict[int, str]:
    if not document_ids:
        return {}
    placeholders = ",".join("?" for _ in document_ids)
    with connect() as connection:
        rows = connection.execute(
            f"""SELECT d.id, COALESCE(j.status, 'pending')
                FROM documents d LEFT JOIN attachment_index_jobs j ON j.document_id = d.id
                WHERE d.id IN ({placeholders})""",
            document_ids,
        )
        return dict(rows)


def claim_vector_job() -> dict[str, Any] | None:
    with connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        now = time.time()
        job = connection.execute(
            """SELECT document_id, action, attempts FROM attachment_index_jobs
               WHERE status != 'ready' AND available_at <= ?
               ORDER BY available_at, document_id LIMIT 1""",
            (now,),
        ).fetchone()
        if job is None:
            return None
        token = uuid.uuid4().hex
        connection.execute(
            """UPDATE attachment_index_jobs SET status = 'indexing', lease_token = ?, available_at = ?
               WHERE document_id = ?""",
            (token, now + 1800, job["document_id"]),
        )
        return {**dict(job), "lease_token": token}


def finish_vector_job(job: dict[str, Any], *, succeeded: bool) -> None:
    document_id, action, token = job["document_id"], job["action"], job["lease_token"]
    with connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            "SELECT action, lease_token FROM attachment_index_jobs WHERE document_id = ?", (document_id,)
        ).fetchone()
        if current is None or current["lease_token"] != token:
            # A late write after an expired lease can be cleaned up by another delete.
            if action == "index" and get_document(document_id, connection) is None:
                connection.execute(
                    "INSERT OR IGNORE INTO attachment_index_jobs(document_id, action, status) VALUES (?, 'delete', 'pending')",
                    (document_id,),
                )
            return
        if succeeded and action == current["action"] == "delete":
            connection.execute("DELETE FROM attachment_index_jobs WHERE document_id = ?", (document_id,))
            return
        status = "ready" if succeeded else "failed"
        attempts = 0 if succeeded else job["attempts"] + 1
        available_at = 0 if succeeded else time.time() + min(300, 2 ** min(attempts, 9))
        if action != current["action"]:
            status, attempts, available_at = "pending", 0, 0
        connection.execute(
            """UPDATE attachment_index_jobs SET status = ?, lease_token = NULL, attempts = ?, available_at = ?
               WHERE document_id = ?""",
            (status, attempts, available_at, document_id),
        )


def document_chunk_batch(document_id: int, *, after_id: int, limit: int) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            """SELECT id AS chunk_id, content FROM chunks
               WHERE document_id = ? AND id > ? ORDER BY id LIMIT ?""",
            (document_id, after_id, limit),
        )
        return [dict(row) for row in rows]


def get_document_openings(document_ids: list[int]) -> dict[int, str]:
    if not document_ids:
        return {}
    placeholders = ",".join("?" for _ in document_ids)
    with connect() as connection:
        rows = connection.execute(
            f"SELECT document_id, content FROM chunks WHERE chunk_index = 0 AND document_id IN ({placeholders})",
            document_ids,
        )
        return dict(rows)


def get_retrieval_chunks(chunk_ids: list[int], document_ids: list[int]) -> dict[int, dict[str, Any]]:
    if not chunk_ids or not document_ids:
        return {}
    chunk_slots = ",".join("?" for _ in chunk_ids)
    document_slots = ",".join("?" for _ in document_ids)
    with connect() as connection:
        rows = connection.execute(
            f"""SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.page_number, c.content, d.filename
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({chunk_slots}) AND c.document_id IN ({document_slots})""",
            [*chunk_ids, *document_ids],
        )
        return {row["chunk_id"]: dict(row) for row in rows}


def search_chunks(query: str, document_ids: list[int], limit: int = 4) -> list[dict[str, Any]]:
    terms = _search_terms(query)
    if not terms or not document_ids:
        return []
    match_expression = " OR ".join(f'"{term.replace(chr(34), chr(34) * 2)}"' for term in terms)
    placeholders = ",".join("?" for _ in document_ids)
    with connect() as connection:
        rows = connection.execute(
            f"""SELECT c.id AS chunk_id, c.document_id, c.chunk_index, c.page_number,
                       c.content, d.filename, bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.id = CAST(chunks_fts.chunk_id AS INTEGER)
                JOIN documents d ON d.id = c.document_id
                WHERE chunks_fts MATCH ? AND c.document_id IN ({placeholders})
                ORDER BY rank ASC LIMIT ?""",
            [match_expression, *document_ids, limit],
        ).fetchall()
        return [dict(row) for row in rows]


def create_task(query: str, document_ids: list[int]) -> str:
    task_id = uuid.uuid4().hex
    now = _now()
    with connect() as connection:
        connection.execute(
            """INSERT INTO research_tasks
               (id, query, document_ids, status, stage, created_at, updated_at)
               VALUES (?, ?, ?, 'queued', '等待开始', ?, ?)""",
            (task_id, query, json.dumps(document_ids), now, now),
        )
    return task_id


def update_task(task_id: str, *, status: str | None = None, stage: str | None = None) -> None:
    assignments = ["updated_at = ?"]
    values: list[Any] = [_now()]
    if status is not None:
        assignments.append("status = ?")
        values.append(status)
    if stage is not None:
        assignments.append("stage = ?")
        values.append(stage)
    values.append(task_id)
    with connect() as connection:
        connection.execute(
            f"UPDATE research_tasks SET {', '.join(assignments)} WHERE id = ?", values
        )


def add_task_event(
    task_id: str,
    event_type: str,
    message: str,
    detail: str | None = None,
    *,
    limit: int | None = None,
) -> None:
    """Persist complete event details; retention is opt-in for callers."""
    if limit is not None and limit < 1:
        raise ValueError("Event retention limit must be positive.")
    with connect() as connection:
        connection.execute(
            """INSERT INTO research_task_events
               (task_id, event_type, message, detail, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (task_id, event_type, message, detail, _now()),
        )
        if limit is not None:
            connection.execute(
                """DELETE FROM research_task_events
                   WHERE task_id = ? AND id NOT IN (
                       SELECT id FROM research_task_events
                       WHERE task_id = ? ORDER BY id DESC LIMIT ?
                   )""",
                (task_id, task_id, limit),
            )


def complete_task(task_id: str, report: str, sources: list[dict[str, Any]], warnings: list[str]) -> None:
    with connect() as connection:
        connection.execute(
            """UPDATE research_tasks SET status = 'completed', stage = '研究完成', report = ?,
               sources_json = ?, warnings_json = ?, error = NULL, updated_at = ? WHERE id = ?""",
            (report, json.dumps(sources, ensure_ascii=False), json.dumps(warnings, ensure_ascii=False), _now(), task_id),
        )


def fail_task(task_id: str, error: str) -> None:
    with connect() as connection:
        connection.execute(
            """UPDATE research_tasks SET status = 'failed', stage = '研究中断', error = ?,
               updated_at = ? WHERE id = ?""",
            (error, _now(), task_id),
        )


def _task_dict(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["document_ids"] = json.loads(result["document_ids"])
    result["sources"] = json.loads(result.pop("sources_json"))
    result["warnings"] = json.loads(result.pop("warnings_json"))
    return result


def get_task(task_id: str, *, include_event_details: bool = True) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute("SELECT * FROM research_tasks WHERE id = ?", (task_id,)).fetchone()
        if not row:
            return None
        task = _task_dict(row)
        detail_column = "detail" if include_event_details else "substr(detail, 1, 520) AS detail"
        events = connection.execute(
            f"""SELECT id AS event_id, event_type, message, {detail_column},
                       length(COALESCE(detail, '')) AS detail_length, created_at
                FROM research_task_events WHERE task_id = ? ORDER BY id""",
            (task_id,),
        ).fetchall()
        task["events"] = [
            {**dict(event), "detail_truncated": len(event["detail"] or "") < event["detail_length"]}
            for event in events
        ]
        budget_row = connection.execute(
            """SELECT detail FROM research_task_events
               WHERE task_id = ? AND event_type = 'budget' ORDER BY id DESC LIMIT 1""",
            (task_id,),
        ).fetchone()
        task["budget"] = json.loads(budget_row["detail"]) if budget_row else None
        return task


def get_task_event(task_id: str, event_id: int) -> dict[str, Any] | None:
    with connect() as connection:
        row = connection.execute(
            """SELECT id AS event_id, event_type, message, detail, created_at
               FROM research_task_events WHERE task_id = ? AND id = ?""",
            (task_id, event_id),
        ).fetchone()
        return dict(row) if row else None


def list_tasks(limit: int = 30) -> list[dict[str, Any]]:
    with connect() as connection:
        rows = connection.execute(
            "SELECT * FROM research_tasks ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_task_dict(row) for row in rows]
