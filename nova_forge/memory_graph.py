"""Memória persistente local em grafo SQLite (inspirado em sqlite-memory-mcp / server-memory)."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List


class LocalMemoryGraph:
    """Grafo leve de entidades, fatos e relações em SQLite local (100% offline)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path))
        con.row_factory = sqlite3.Row
        return con

    def _init_schema(self) -> None:
        with closing(self._connect()) as con, con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS entities (
                    name TEXT PRIMARY KEY,
                    entity_type TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(entity_name) REFERENCES entities(name) ON DELETE CASCADE
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS relations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src TEXT NOT NULL,
                    rel TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def remember(self, entity: str, content: str, entity_type: str = "nota") -> Dict[str, Any]:
        now = time.time()
        ent = entity.strip()
        txt = content.strip()
        if not ent or not txt:
            raise ValueError("Informe entidade e conteúdo para memorizar.")
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT INTO entities(name, entity_type, updated_at) VALUES(?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET entity_type=excluded.entity_type, updated_at=excluded.updated_at",
                (ent, entity_type.strip() or "nota", now),
            )
            con.execute(
                "INSERT INTO observations(entity_name, content, created_at) VALUES(?,?,?)",
                (ent, txt, now),
            )
        return {"saved": True, "entity": ent, "entity_type": entity_type, "content": txt}

    def relate(self, src: str, rel: str, dst: str) -> Dict[str, Any]:
        now = time.time()
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT INTO relations(src, rel, dst, created_at) VALUES(?,?,?,?)",
                (src.strip(), rel.strip(), dst.strip(), now),
            )
        return {"saved": True, "src": src.strip(), "rel": rel.strip(), "dst": dst.strip()}

    def search(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        q = f"%{query.strip()}%"
        with closing(self._connect()) as con, con:
            rows = con.execute(
                """
                SELECT o.entity_name, e.entity_type, o.content
                FROM observations o
                JOIN entities e ON e.name = o.entity_name
                WHERE o.entity_name LIKE ? OR o.content LIKE ?
                ORDER BY o.id DESC
                LIMIT ?
                """,
                (q, q, max(1, min(50, limit))),
            ).fetchall()
        return [dict(r) for r in rows]
