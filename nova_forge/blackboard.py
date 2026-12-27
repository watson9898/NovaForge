"""Blackboard compartilhado e Memória Auto-Evolutiva em SQLite WAL + FTS5 (zero dependências pesadas)."""

from __future__ import annotations

from .domain_router import normalize

import asyncio
import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=5000;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    domain TEXT NOT NULL,
    strategy TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    final_answer TEXT DEFAULT '',
    best_score REAL DEFAULT 0.0,
    user_feedback INTEGER DEFAULT 0,
    total_ms REAL DEFAULT 0.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_turns (
    turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    cycle INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    content TEXT NOT NULL,
    thinking TEXT DEFAULT '',
    metadata_json TEXT DEFAULT '{}',
    duration_ms REAL DEFAULT 0.0,
    created_at REAL NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS verifications (
    verif_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    cycle INTEGER NOT NULL DEFAULT 0,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    checks_json TEXT NOT NULL,
    feedback TEXT DEFAULT '',
    created_at REAL NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS learned_lessons (
    lesson_id INTEGER PRIMARY KEY AUTOINCREMENT,
    domain TEXT NOT NULL,
    title TEXT NOT NULL,
    pattern TEXT NOT NULL,
    lesson TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'candidate', -- candidate | verified | promoted | deprecated
    confidence REAL NOT NULL DEFAULT 0.6,
    helpful_count INTEGER NOT NULL DEFAULT 0,
    harmful_count INTEGER NOT NULL DEFAULT 0,
    source_session_id TEXT DEFAULT '',
    promoted_skill_path TEXT DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS learned_lessons_fts USING fts5(
    title,
    pattern,
    lesson,
    domain,
    content='learned_lessons',
    content_rowid='lesson_id'
);

CREATE TRIGGER IF NOT EXISTS lessons_ai AFTER INSERT ON learned_lessons BEGIN
    INSERT INTO learned_lessons_fts(rowid, title, pattern, lesson, domain)
    VALUES (new.lesson_id, new.title, new.pattern, new.lesson, new.domain);
END;

CREATE TRIGGER IF NOT EXISTS lessons_ad AFTER DELETE ON learned_lessons BEGIN
    INSERT INTO learned_lessons_fts(learned_lessons_fts, rowid, title, pattern, lesson, domain)
    VALUES ('delete', old.lesson_id, old.title, old.pattern, old.lesson, old.domain);
END;

CREATE TRIGGER IF NOT EXISTS lessons_au AFTER UPDATE ON learned_lessons BEGIN
    INSERT INTO learned_lessons_fts(learned_lessons_fts, rowid, title, pattern, lesson, domain)
    VALUES ('delete', old.lesson_id, old.title, old.pattern, old.lesson, old.domain);
    INSERT INTO learned_lessons_fts(rowid, title, pattern, lesson, domain)
    VALUES (new.lesson_id, new.title, new.pattern, new.lesson, new.domain);
END;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL, -- builtin_skill | user_skill | learned_skill
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    file_path TEXT NOT NULL,
    mtime REAL NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding_json TEXT DEFAULT '',
    embedding_blob BLOB,
    embedding_model TEXT DEFAULT '',
    embedding_dim INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_knowledge_source ON knowledge_chunks(source_id);

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts USING fts5(
    title,
    domain,
    content,
    content='knowledge_chunks',
    content_rowid='chunk_id'
);

CREATE TRIGGER IF NOT EXISTS kc_ai AFTER INSERT ON knowledge_chunks BEGIN
    INSERT INTO knowledge_chunks_fts(rowid, title, domain, content)
    VALUES (new.chunk_id, new.title, new.domain, new.content);
END;

CREATE TRIGGER IF NOT EXISTS kc_ad AFTER DELETE ON knowledge_chunks BEGIN
    INSERT INTO knowledge_chunks_fts(knowledge_chunks_fts, rowid, title, domain, content)
    VALUES ('delete', old.chunk_id, old.title, old.domain, old.content);
END;

CREATE TRIGGER IF NOT EXISTS kc_au AFTER UPDATE OF title, domain, content ON knowledge_chunks BEGIN
    INSERT INTO knowledge_chunks_fts(knowledge_chunks_fts, rowid, title, domain, content)
    VALUES ('delete', old.chunk_id, old.title, old.domain, old.content);
    INSERT INTO knowledge_chunks_fts(rowid, title, domain, content)
    VALUES (new.chunk_id, new.title, new.domain, new.content);
END;

CREATE TABLE IF NOT EXISTS bandit_stats (
    domain TEXT NOT NULL,
    arm TEXT NOT NULL,
    pulls INTEGER NOT NULL DEFAULT 0,
    total_reward REAL NOT NULL DEFAULT 0.0,
    auto_pulls INTEGER NOT NULL DEFAULT 0,
    auto_reward REAL NOT NULL DEFAULT 0.0,
    human_up INTEGER NOT NULL DEFAULT 0,
    human_down INTEGER NOT NULL DEFAULT 0,
    last_updated REAL NOT NULL,
    PRIMARY KEY (domain, arm)
);

CREATE TABLE IF NOT EXISTS structural_metrics (
    domain TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    code TEXT NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    last_updated REAL NOT NULL,
    PRIMARY KEY (domain, event_kind, code)
);
"""


def _fts_query(raw: str) -> str:
    """Sanitiza consulta para SQLite FTS5 evitando erros de sintaxe com símbolos."""
    ignored = set(("de da do dos das as os em com para por um uma uns umas que como meu minha "
                   "no na nos nas isso sobre ao aos se ou me mais sem entre qual quais posso "
                   "quero crie criar faca calcule calcular explique analise mostre modele usando").split())
    tokens = [t for t in "".join(ch if ch.isalnum() else " " for ch in normalize(raw)).split()
              if len(t) >= 2 and t not in ignored]
    if not tokens:
        return ""
    uniq = list(dict.fromkeys(tokens))[:12]
    return " OR ".join(f'"{t}"' for t in uniq)


class BlackboardDB:
    """Camada thread-safe e async-friendly sobre SQLite WAL + FTS5."""

    def __init__(self, db_path: Path, *, retain_text: bool = False) -> None:
        self.retain_text = retain_text
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(SCHEMA_SQL)
                # Migrações seguras e idempotentes para bancos criados em versões anteriores
                kc_cols = {r["name"] for r in conn.execute("PRAGMA table_info(knowledge_chunks)").fetchall()}
                for col, ddl in (
                    ("embedding_blob", "BLOB"),
                    ("embedding_model", "TEXT DEFAULT ''"),
                    ("embedding_dim", "INTEGER DEFAULT 0"),
                ):
                    if col not in kc_cols:
                        conn.execute(f"ALTER TABLE knowledge_chunks ADD COLUMN {col} {ddl}")
                bs_cols = {r["name"] for r in conn.execute("PRAGMA table_info(bandit_stats)").fetchall()}
                for col, ddl in (
                    ("auto_pulls", "INTEGER NOT NULL DEFAULT 0"),
                    ("auto_reward", "REAL NOT NULL DEFAULT 0.0"),
                    ("human_up", "INTEGER NOT NULL DEFAULT 0"),
                    ("human_down", "INTEGER NOT NULL DEFAULT 0"),
                ):
                    if col not in bs_cols:
                        conn.execute(f"ALTER TABLE bandit_stats ADD COLUMN {col} {ddl}")
                conn.commit()
            finally:
                conn.close()

    def _run_write(self, fn):
        with self._lock:
            conn = self._connect()
            try:
                res = fn(conn)
                conn.commit()
                return res
            finally:
                conn.close()

    def _run_read(self, fn):
        conn = self._connect()
        try:
            return fn(conn)
        finally:
            conn.close()

    async def call_write(self, fn):
        return await asyncio.to_thread(self._run_write, fn)

    async def call_read(self, fn):
        return await asyncio.to_thread(self._run_read, fn)

    # --- Sessions & Turns ---
    def create_session_sync(self, goal: str, domain: str, strategy: str) -> str:
        sid = uuid.uuid4().hex[:12]
        now = time.time()

        def _op(conn: sqlite3.Connection) -> str:
            conn.execute(
                "INSERT INTO sessions(session_id, goal, domain, strategy, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, 'running', ?, ?)",
                (sid, goal if self.retain_text else "", domain, strategy, now, now),
            )
            return sid

        return self._run_write(_op)

    def finish_session_sync(self, session_id: str, status: str, final_answer: str, best_score: float, total_ms: float) -> None:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE sessions SET status=?, final_answer=?, best_score=?, total_ms=?, updated_at=? WHERE session_id=?",
                (status, final_answer if self.retain_text else "", best_score, total_ms, now, session_id),
            )

        self._run_write(_op)

    def set_user_feedback_sync(self, session_id: str, feedback: int) -> Optional[Dict[str, Any]]:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not row or row["user_feedback"] or row["status"] not in ("completed", "needs_review"):
                return None
            updated = conn.execute(
                "UPDATE sessions SET user_feedback=?, updated_at=? WHERE session_id=? AND user_feedback=0",
                (1 if feedback > 0 else -1, now, session_id),
            )
            return dict(row) if updated.rowcount == 1 else None

        return self._run_write(_op)

    def add_turn_sync(
        self,
        session_id: str,
        cycle: int,
        role: str,
        model: str,
        content: str,
        thinking: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0,
    ) -> int:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO agent_turns(session_id, cycle, role, model, content, thinking, metadata_json, duration_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    cycle,
                    role,
                    model if self.retain_text else "",
                    content if self.retain_text else "",
                    thinking if self.retain_text else "",
                    json.dumps(metadata or {}, ensure_ascii=False) if self.retain_text else "{}",
                    duration_ms,
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

        return self._run_write(_op)

    def add_verification_sync(
        self,
        session_id: str,
        cycle: int,
        passed: bool,
        score: float,
        checks: List[Dict[str, Any]],
        feedback: str,
    ) -> int:
        if not self.retain_text:
            checks, feedback = [], ""
        now = time.time()

        def _op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO verifications(session_id, cycle, passed, score, checks_json, feedback, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, cycle, 1 if passed else 0, score, json.dumps(checks, ensure_ascii=False), feedback, now),
            )
            return int(cur.lastrowid or 0)

        return self._run_write(_op)

    def list_sessions_sync(self, limit: int = 20) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT session_id, goal, domain, strategy, status, best_score, user_feedback, total_ms, created_at "
                "FROM sessions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def get_session_detail_sync(self, session_id: str) -> Optional[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            s = conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not s:
                return None
            turns = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM agent_turns WHERE session_id=? ORDER BY turn_id ASC", (session_id,)
                ).fetchall()
            ]
            verifs = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM verifications WHERE session_id=? ORDER BY verif_id ASC", (session_id,)
                ).fetchall()
            ]
            return {"session": dict(s), "turns": turns, "verifications": verifs}

        return self._run_read(_op)

    # --- Knowledge Chunks ---
    def replace_source_chunks_sync(
        self,
        source_id: str,
        source_type: str,
        title: str,
        domain: str,
        file_path: str,
        mtime: float,
        chunks: List[Tuple[str, Optional[List[float]]]],
    ) -> int:
        def _op(conn: sqlite3.Connection) -> int:
            conn.execute("DELETE FROM knowledge_chunks WHERE source_id=?", (source_id,))
            for idx, (text, emb) in enumerate(chunks):
                emb_json = json.dumps(emb) if emb else ""
                conn.execute(
                    "INSERT INTO knowledge_chunks(source_id, source_type, title, domain, file_path, mtime, chunk_index, content, embedding_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (source_id, source_type, title, domain, file_path, mtime, idx, text, emb_json),
                )
            return len(chunks)

        return self._run_write(_op)

    def get_source_mtime_sync(self, source_id: str) -> Optional[float]:
        def _op(conn: sqlite3.Connection) -> Optional[float]:
            row = conn.execute("SELECT mtime FROM knowledge_chunks WHERE source_id=? LIMIT 1", (source_id,)).fetchone()
            return float(row["mtime"]) if row else None

        return self._run_read(_op)

    def list_knowledge_sources_sync(self) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT source_id, source_type, title, domain, file_path, COUNT(*) AS chunks, "
                "SUM(CASE WHEN (embedding_blob IS NOT NULL AND length(embedding_blob) > 0) "
                "OR embedding_json != '' THEN 1 ELSE 0 END) AS embedded_chunks "
                "FROM knowledge_chunks GROUP BY source_id ORDER BY source_type, title"
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def search_knowledge_fts_sync(self, query: str, domain: Optional[str] = None, limit: int = 8) -> List[Dict[str, Any]]:
        fq = _fts_query(query)
        if not fq:
            return []

        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT kc.chunk_id, kc.source_id, kc.source_type, kc.title, kc.domain, kc.content, "
                "bm25(knowledge_chunks_fts, 2.5, 0.0, 1.0) AS relevance "
                "FROM knowledge_chunks_fts f JOIN knowledge_chunks kc ON kc.chunk_id = f.rowid "
                "WHERE knowledge_chunks_fts MATCH ? "
                "ORDER BY relevance * CASE WHEN kc.domain = ? THEN 1.10 ELSE 1 END, kc.chunk_id LIMIT ?",
                (fq, domain, limit),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def get_embedded_chunks_sync(self, limit: int = 200) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT chunk_id, source_id, source_type, title, domain, content, "
                "embedding_blob, embedding_model, embedding_dim, embedding_json "
                "FROM knowledge_chunks "
                "WHERE (embedding_blob IS NOT NULL AND length(embedding_blob) > 0) OR embedding_json != '' "
                "LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def get_embedding_signature_sync(self, model: Optional[str] = None) -> Tuple[int, int, str]:
        """Assinatura barata para invalidação de cache vetorial em memória."""
        def _op(conn: sqlite3.Connection) -> Tuple[int, int, str]:
            if model:
                row = conn.execute(
                    "SELECT COUNT(*) AS n, COALESCE(MAX(chunk_id), 0) AS m "
                    "FROM knowledge_chunks WHERE embedding_model = ? AND embedding_blob IS NOT NULL",
                    (model,),
                ).fetchone()
                return int(row["n"]), int(row["m"]), model
            row = conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(MAX(chunk_id), 0) AS m "
                "FROM knowledge_chunks WHERE embedding_blob IS NOT NULL AND length(embedding_blob) > 0"
            ).fetchone()
            return int(row["n"]), int(row["m"]), ""

        return self._run_read(_op)

    def get_embedding_blobs_sync(self, model: Optional[str] = None) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            if model:
                rows = conn.execute(
                    "SELECT chunk_id, embedding_blob, embedding_model, embedding_dim "
                    "FROM knowledge_chunks WHERE embedding_blob IS NOT NULL AND length(embedding_blob) > 0 "
                    "AND embedding_model = ? ORDER BY chunk_id",
                    (model,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT chunk_id, embedding_blob, embedding_model, embedding_dim "
                    "FROM knowledge_chunks WHERE embedding_blob IS NOT NULL AND length(embedding_blob) > 0 "
                    "ORDER BY chunk_id"
                ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def get_chunks_by_ids_sync(self, chunk_ids: List[int]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)

        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                f"SELECT chunk_id, source_id, source_type, title, domain, content "
                f"FROM knowledge_chunks WHERE chunk_id IN ({placeholders})",
                tuple(int(i) for i in chunk_ids),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    # --- Lessons (Self-Improving Memory) ---
    def insert_lesson_sync(
        self,
        domain: str,
        title: str,
        pattern: str,
        lesson: str,
        status: str = "verified",
        confidence: float = 0.7,
        source_session_id: str = "",
    ) -> int:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO learned_lessons(domain, title, pattern, lesson, status, confidence, source_session_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (domain, title, pattern, lesson, status, confidence, source_session_id, now, now),
            )
            return int(cur.lastrowid or 0)

        return self._run_write(_op)

    def search_lessons_fts_sync(
        self,
        query: str,
        domain: Optional[str] = None,
        limit: int = 4,
        include_all_statuses: bool = False,
    ) -> List[Dict[str, Any]]:
        fq = _fts_query(query)
        if not fq:
            return []

        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            status_clause = "" if include_all_statuses else "AND l.status IN ('verified', 'promoted')"
            rows = conn.execute(
                f"SELECT l.*, bm25(learned_lessons_fts) AS rank "
                f"FROM learned_lessons_fts f JOIN learned_lessons l ON l.lesson_id = f.rowid "
                f"WHERE learned_lessons_fts MATCH ? {status_clause} "
                f"ORDER BY (CASE WHEN l.domain = ? THEN 0 ELSE 1 END), l.confidence DESC, rank LIMIT ?",
                (fq, domain or "", limit),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def get_lesson_sync(self, lesson_id: int) -> Optional[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM learned_lessons WHERE lesson_id=?", (lesson_id,)).fetchone()
            return dict(row) if row else None

        return self._run_read(_op)

    def list_lessons_sync(self, limit: int = 50) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT * FROM learned_lessons ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def update_lesson_feedback_sync(self, lesson_id: int, helpful: bool) -> Optional[Dict[str, Any]]:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            row = conn.execute("SELECT * FROM learned_lessons WHERE lesson_id=?", (lesson_id,)).fetchone()
            if not row:
                return None
            h_ok = int(row["helpful_count"]) + (1 if helpful else 0)
            h_bad = int(row["harmful_count"]) + (0 if helpful else 1)
            total = h_ok + h_bad
            conf = round((h_ok + 1.0) / (total + 2.0), 3)
            status = row["status"]
            if h_bad >= 2 and conf < 0.4:
                status = "deprecated"
            conn.execute(
                "UPDATE learned_lessons SET helpful_count=?, harmful_count=?, confidence=?, status=?, updated_at=? WHERE lesson_id=?",
                (h_ok, h_bad, conf, status, now, lesson_id),
            )
            updated = conn.execute("SELECT * FROM learned_lessons WHERE lesson_id=?", (lesson_id,)).fetchone()
            return dict(updated) if updated else None

        return self._run_write(_op)

    def set_lesson_status_sync(self, lesson_id: int, status: str, skill_path: str = "") -> Optional[Dict[str, Any]]:
        now = time.time()

        def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            conn.execute(
                "UPDATE learned_lessons SET status=?, promoted_skill_path=COALESCE(NULLIF(?, ''), promoted_skill_path), updated_at=? "
                "WHERE lesson_id=?",
                (status, skill_path, now, lesson_id),
            )
            row = conn.execute("SELECT * FROM learned_lessons WHERE lesson_id=?", (lesson_id,)).fetchone()
            return dict(row) if row else None

        return self._run_write(_op)

    # --- Bandit Stats ---
    def get_bandit_stats_sync(self, domain: Optional[str] = None) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            if domain:
                rows = conn.execute("SELECT * FROM bandit_stats WHERE domain=?", (domain,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM bandit_stats ORDER BY domain, arm").fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)

    def record_bandit_reward_sync(self, domain: str, arm: str, reward: float, *, source: str = "auto") -> None:
        now = time.time()
        clamped = max(0.0, min(1.0, float(reward)))
        is_human = source == "human"
        a_pull = 0 if is_human else 1
        a_rew = 0.0 if is_human else clamped
        h_up = 1 if (is_human and clamped >= 0.5) else 0
        h_dn = 1 if (is_human and clamped < 0.5) else 0

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO bandit_stats(domain, arm, pulls, total_reward, auto_pulls, auto_reward, human_up, human_down, last_updated) "
                "VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(domain, arm) DO UPDATE SET "
                "pulls=pulls+1, total_reward=total_reward+excluded.total_reward, "
                "auto_pulls=auto_pulls+excluded.auto_pulls, auto_reward=auto_reward+excluded.auto_reward, "
                "human_up=human_up+excluded.human_up, human_down=human_down+excluded.human_down, "
                "last_updated=excluded.last_updated",
                (domain, arm, clamped, a_pull, a_rew, h_up, h_dn, now),
            )

        self._run_write(_op)

    # --- Anonymized Structural Learning Metrics (privacy-safe) ---
    def record_structural_metric_sync(self, domain: str, event_kind: str, code: str) -> None:
        now = time.time()
        dom = (domain or "general")[:32]
        kind = (event_kind or "event")[:40]
        sym = (code or "unknown")[:64]

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO structural_metrics(domain, event_kind, code, count, last_updated) "
                "VALUES (?, ?, ?, 1, ?) "
                "ON CONFLICT(domain, event_kind, code) DO UPDATE SET "
                "count=count+1, last_updated=excluded.last_updated",
                (dom, kind, sym, now),
            )

        self._run_write(_op)

    def get_structural_metrics_sync(self, limit: int = 50) -> List[Dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
            rows = conn.execute(
                "SELECT domain, event_kind, code, count, last_updated "
                "FROM structural_metrics ORDER BY count DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

        return self._run_read(_op)
