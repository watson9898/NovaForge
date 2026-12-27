"""Indexador de Skills & Conhecimento (SQLite FTS5/BM25 + embeddings float32 BLOB vetorizados)."""

from __future__ import annotations

import asyncio
import json
import math
import re
import struct
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from .blackboard import BlackboardDB
from .config import ForgeConfig
from .llm_client import LocalEngineClient

SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)
DEFAULT_EMBED_MODEL = "nomic-embed-text:latest"


def pack_f32(vec: List[float]) -> bytes:
    """Empacota vetor float32 little-endian (4 bytes/dim vs ~10 bytes/dim em JSON)."""
    if np is not None:
        return np.asarray(vec, dtype=np.float32).tobytes()
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_f32(blob: bytes) -> List[float]:
    arr = array("f")
    arr.frombytes(blob)
    return arr.tolist()


@dataclass
class ContextBundle:
    skills: List[Dict[str, Any]] = field(default_factory=list)
    lessons: List[Dict[str, Any]] = field(default_factory=list)
    total_tokens_est: int = 0

    def render_prompt_block(self) -> str:
        parts: List[str] = []
        if self.skills:
            parts.append("[CONHECIMENTO E FONTES COMPROVADAS — cite apenas títulos/páginas presentes abaixo]")
            for s in self.skills:
                src_kind = s.get("source_type", "fonte")
                parts.append(f"- [Fonte: {s['title']} | tipo={src_kind}]: {s['excerpt']}")
        if self.lessons:
            parts.append("[LIÇÕES APRENDIDAS VERIFICADAS]")
            for l in self.lessons:
                parts.append(f"- {l['title']}: {l['lesson']}")
        return "\n".join(parts)

    def to_summary(self) -> Dict[str, Any]:
        return {
            "skills": [{"title": s["title"], "source_type": s["source_type"], "domain": s["domain"]} for s in self.skills],
            "lessons": [{"lesson_id": l["lesson_id"], "title": l["title"], "confidence": l["confidence"]} for l in self.lessons],
            "total_tokens_est": self.total_tokens_est,
        }


def _document_chunks(path: Path) -> List[str]:
    """Página física do PDF, iniciando em 1. PDFs digitalizados precisam de OCR prévio."""
    if path.suffix.lower() != ".pdf":
        return _chunk_markdown(path.read_text(encoding="utf-8", errors="replace"), 850)
    import pymupdf
    chunks = []
    with pymupdf.open(str(path)) as doc:
        for page_no, page in enumerate(doc, 1):
            for part in _chunk_markdown(page.get_text("text"), 820):
                chunks.append(f"[PDF p. {page_no}] {part}")
    return chunks


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _infer_domain(name: str, text: str) -> str:
    """Classifica domínio priorizando o nome da skill e usando word boundaries (evita 'ui' em 'guia')."""
    name_low = name.lower()
    if any(k in name_low for k in ("math", "tensor", "fourier", "laplace", "caderno", "electrical", "vibration")):
        return "math"
    if any(k in name_low for k in ("architecture", "hardware", "bambu", "lattice", "cad")):
        return "architecture"
    if any(k in name_low for k in ("web", "html", "ui", "ux", "design", "banner", "unslop", "hyperframes")):
        return "web"
    if any(k in name_low for k in ("programming", "code", "ponytail", "obscura", "token-saver")):
        return "code"
    if "ai-foundations" in name_low:
        return "general"

    low = f"{name_low} {text[:300].lower()}"
    if re.search(r"\b(math|fourier|laplace|calculo|cálculo|tensor|álgebra)\b", low):
        return "math"
    if re.search(r"\b(hardware|architecture|arquitetura|gpu|vram|cuda)\b", low):
        return "architecture"
    if re.search(r"\b(html|css|ui|ux|design|unslop|banner|frontend)\b", low):
        return "web"
    if re.search(r"\b(code|python|rust|ast|compiler|sql|obscura)\b", low):
        return "code"
    return "general"


def _chunk_markdown(text: str, max_chars: int = 900) -> List[str]:
    """Conserva também o fim das seções longas."""
    chunks = []
    for section in re.split(r"(?m)(?=^## )", text):
        section = section.strip()
        start = 0
        while start < len(section):
            end = min(len(section), start + max_chars)
            if end < len(section):
                split = section.rfind(" ", start + max_chars // 2, end)
                if split > start:
                    end = split
            part = section[start:end].strip()
            if part:
                chunks.append(part)
            start = end
    return chunks


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


class KnowledgeBase:
    """Indexa skills embutidas, fontes explícitas e skills aprendidas em SQLite FTS5 + vetores float32 BLOB."""

    def __init__(self, db: BlackboardDB, config: ForgeConfig) -> None:
        self.db = db
        self.config = config
        self._vec_cache_key: Optional[Tuple[int, int, str]] = None
        self._vec_ids: List[int] = []
        self._vec_matrix: Any = None  # np.ndarray (N, D) L2-normalizada

    def _invalidate_vec_cache(self) -> None:
        self._vec_cache_key = None
        self._vec_ids = []
        self._vec_matrix = None

    def _collect_skill_files(self) -> List[Tuple[str, str, str, Path]]:
        files: List[Tuple[str, str, str, Path]] = []

        if self.config.skills_dir.is_dir():
            root = self.config.skills_dir.resolve()
            for md in sorted(self.config.skills_dir.glob("*.md")):
                try:
                    res = md.resolve()
                    res.relative_to(root)
                    files.append((f"builtin:{md.stem}", "builtin_skill", md.stem, res))
                except (OSError, ValueError):
                    continue

        if self.config.learned_skills_dir.is_dir():
            root = self.config.learned_skills_dir.resolve()
            for md in sorted(self.config.learned_skills_dir.glob("*.md")):
                if md.name.lower() == "readme.md":
                    continue
                try:
                    res = md.resolve()
                    res.relative_to(root)
                    files.append((f"learned:{md.stem}", "learned_skill", md.stem, res))
                except (OSError, ValueError):
                    continue

        if self.config.user_skills_dir and self.config.user_skills_dir.is_dir():
            root = self.config.user_skills_dir.resolve()
            for skill_dir in sorted(self.config.user_skills_dir.iterdir()):
                if not skill_dir.is_dir():
                    continue
                md = skill_dir / "SKILL.md"
                if not md.is_file():
                    continue
                try:
                    res = md.resolve()
                    res.relative_to(root)
                    files.append((f"user:{skill_dir.name}", "user_skill", skill_dir.name, res))
                except (OSError, ValueError):
                    continue

        if self.config.academic_dir.is_dir():
            root = self.config.academic_dir.resolve()
            for doc_file in sorted(self.config.academic_dir.rglob("*")):
                if not doc_file.is_file() or doc_file.name.lower() == "leia_aqui.txt":
                    continue
                if doc_file.suffix.lower() not in (".pdf", ".md", ".txt"):
                    continue
                try:
                    res = doc_file.resolve()
                    res.relative_to(root)
                    rel_id = res.relative_to(root).as_posix()
                    files.append((f"academic:{rel_id}", "academic_doc", doc_file.stem, res))
                except (OSError, ValueError):
                    continue

        return files

    def sync_index_sync(self, force: bool = False) -> Dict[str, int]:
        indexed_files = 0
        skipped_files = 0
        total_chunks = 0
        unreadable = 0

        files = self._collect_skill_files()
        active = {entry[0] for entry in files}
        stale = [(row["source_id"],) for row in self.db.list_knowledge_sources_sync()
                 if row["source_id"] not in active and row["source_type"] in
                 ("academic_doc", "builtin_skill", "user_skill", "learned_skill")]
        if stale:
            self.db._run_write(lambda conn: conn.executemany(
                "DELETE FROM knowledge_chunks WHERE source_id=?", stale))
            self._invalidate_vec_cache()
        for source_id, source_type, title, path in files:
            try:
                st = path.stat()
                prev_mtime = self.db.get_source_mtime_sync(source_id)
                if not force and prev_mtime is not None and abs(prev_mtime - st.st_mtime) < 0.01:
                    skipped_files += 1
                    continue
                chunks = _document_chunks(path)
                if not chunks:
                    raise ValueError("Documento sem texto legível")
                raw = chunks[0]
                domain = _infer_domain(title, raw)
                n = self.db.replace_source_chunks_sync(
                    source_id=source_id,
                    source_type=source_type,
                    title=title,
                    domain=domain,
                    file_path=source_id,
                    mtime=st.st_mtime,
                    chunks=[(c, None) for c in chunks],
                )
                indexed_files += 1
                total_chunks += n
                self._invalidate_vec_cache()
            except (OSError, RuntimeError, ValueError, ImportError):
                unreadable += 1
                self.db._run_write(lambda conn: conn.execute(
                    "DELETE FROM knowledge_chunks WHERE source_id=?", (source_id,)))
                self._invalidate_vec_cache()

        return {"unreadable": unreadable, "indexed_files": indexed_files, "skipped_files": skipped_files, "chunks_written": total_chunks}

    def migrate_embeddings_to_blob_sync(self, vacuum: bool = False) -> Dict[str, int]:
        """Converte registros legados embedding_json para embedding_blob float32 (2.4x menor, ~100x mais rápido)."""
        migrated = 0
        skipped = 0
        last_id = 0
        while True:
            rows = self.db._run_read(lambda conn: conn.execute(
                "SELECT chunk_id, embedding_json FROM knowledge_chunks "
                "WHERE chunk_id > ? AND embedding_json != '' "
                "AND (embedding_blob IS NULL OR length(embedding_blob) = 0) "
                "ORDER BY chunk_id LIMIT 200",
                (last_id,),
            ).fetchall())
            if not rows:
                break
            last_id = rows[-1]["chunk_id"]
            updates = []
            for r in rows:
                try:
                    data = json.loads(r["embedding_json"])
                    if isinstance(data, dict):
                        model = str(data.get("model") or "")
                        vec = data.get("vec") or []
                    elif isinstance(data, list):
                        model = ""
                        vec = data
                    else:
                        skipped += 1
                        continue
                    if not vec or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vec):
                        skipped += 1
                        continue
                    blob = pack_f32(vec)
                    updates.append((blob, model, len(vec), "", r["chunk_id"]))
                except (TypeError, ValueError, KeyError):
                    skipped += 1
            if updates:
                self.db._run_write(lambda conn: conn.executemany(
                    "UPDATE knowledge_chunks SET embedding_blob=?, embedding_model=?, embedding_dim=?, embedding_json=? "
                    "WHERE chunk_id=?",
                    updates,
                ))
                migrated += len(updates)
        if migrated:
            self._invalidate_vec_cache()
        if vacuum and migrated:
            self.db._run_write(lambda conn: conn.execute("VACUUM"))
        return {"migrated": migrated, "skipped": skipped}

    async def index_embeddings_batch(self, client, embed_model: str) -> Dict[str, int]:
        """Indexação vetorial em lote gravando direto em BLOB float32."""
        embedded_chunks = 0
        seen = set()
        last_id = 0
        while True:
            rows = self.db._run_read(lambda conn: conn.execute(
                "SELECT chunk_id, source_id, content FROM knowledge_chunks WHERE chunk_id > ? "
                "AND (embedding_blob IS NULL OR length(embedding_blob) = 0) AND embedding_json = '' "
                "ORDER BY chunk_id LIMIT 12",
                (last_id,),
            ).fetchall())
            if not rows:
                break
            last_id = rows[-1]["chunk_id"]
            texts = [r["content"] for r in rows]
            if embed_model.startswith("nomic"):
                texts = ["search_document: " + t for t in texts]
            vectors = await client.embed(embed_model, texts)
            if len(vectors) != len(rows) or not all(vectors):
                raise ValueError("Lote de embeddings incompleto")
            updates = [
                (pack_f32(vec), embed_model, len(vec), "", r["chunk_id"])
                for r, vec in zip(rows, vectors)
            ]
            await self.db.call_write(lambda conn: conn.executemany(
                "UPDATE knowledge_chunks SET embedding_blob=?, embedding_model=?, embedding_dim=?, embedding_json=? "
                "WHERE chunk_id=?",
                updates,
            ))
            seen.update(r["source_id"] for r in rows)
            embedded_chunks += len(rows)
        if embedded_chunks:
            self._invalidate_vec_cache()
        return {"embedded_files": len(seen), "embedded_chunks": embedded_chunks}

    def _resolve_embed_url(self) -> Optional[str]:
        return self.config.embed_url or self.config.novallm_url

    async def search(
        self,
        query: str,
        domain: str,
        semantic: bool = False,
        *,
        embed_client: Optional[LocalEngineClient] = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
    ):
        vector = None
        mode = "FTS5"
        if semantic:
            mode = "FTS5 (vetores indisponíveis)"
            owns_client = False
            client = embed_client
            try:
                sources = await asyncio.to_thread(self.db.list_knowledge_sources_sync)
                count = sum(s["embedded_chunks"] for s in sources)
                if count:
                    if client is None:
                        url = self._resolve_embed_url()
                        if not url:
                            return await asyncio.to_thread(self.retrieve_sync, query, domain, None, None, embed_model), mode
                        client = LocalEngineClient(url, self.config.novallm_api_key if url == self.config.novallm_url else "")
                        owns_client = True
                    q_text = ("search_query: " + query) if embed_model.startswith("nomic") else query
                    vecs = await asyncio.wait_for(client.embed(embed_model, [q_text]), 12)
                    if vecs and vecs[0]:
                        vector = vecs[0]
                        mode = f"FTS5 + vetores ({count}/{sum(s['chunks'] for s in sources)})"
            except (asyncio.TimeoutError, httpx.HTTPError, ValueError, TypeError, RuntimeError):
                pass
            finally:
                if owns_client and client is not None:
                    await client.aclose()
        return await asyncio.to_thread(self.retrieve_sync, query, domain, None, vector, embed_model), mode

    def _vector_topk_sync(
        self,
        query_embedding: List[float],
        embed_model: Optional[str],
        top_k: int = 8,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """Busca cosseno vetorizada via NumPy sobre BLOB float32 (com fallback legado)."""
        q_dim = len(query_embedding)
        if q_dim == 0:
            return []

        if np is not None:
            sig = self.db.get_embedding_signature_sync(embed_model)
            if sig[0] > 0:
                if self._vec_cache_key != sig or self._vec_matrix is None:
                    rows = self.db.get_embedding_blobs_sync(embed_model)
                    ids: List[int] = []
                    vecs: List[Any] = []
                    dim = None
                    for r in rows:
                        r_dim = int(r["embedding_dim"] or 0)
                        blob = r["embedding_blob"]
                        if not blob or r_dim <= 0 or len(blob) != r_dim * 4:
                            continue
                        if dim is None:
                            dim = r_dim
                        elif r_dim != dim:
                            continue
                        ids.append(int(r["chunk_id"]))
                        vecs.append(np.frombuffer(blob, dtype=np.float32))
                    if vecs:
                        mat = np.vstack(vecs).astype(np.float32, copy=False)
                        norms = np.linalg.norm(mat, axis=1, keepdims=True)
                        norms = np.where(norms <= 1e-12, 1.0, norms)
                        mat = mat / norms
                        self._vec_cache_key = sig
                        self._vec_ids = ids
                        self._vec_matrix = mat
                    else:
                        self._vec_cache_key = sig
                        self._vec_ids = []
                        self._vec_matrix = None

                if self._vec_matrix is not None and self._vec_matrix.shape[1] == q_dim:
                    q = np.asarray(query_embedding, dtype=np.float32)
                    qn = float(np.linalg.norm(q))
                    if qn <= 1e-12:
                        return []
                    sims = self._vec_matrix @ (q / qn)
                    k = min(top_k, sims.shape[0])
                    if k <= 0:
                        return []
                    idx = np.argpartition(sims, -k)[-k:]
                    idx = idx[np.argsort(sims[idx])[::-1]]
                    picked_ids = [self._vec_ids[int(i)] for i in idx if float(sims[int(i)]) > 0.0]
                    by_id = {r["chunk_id"]: r for r in self.db.get_chunks_by_ids_sync(picked_ids)}
                    return [
                        (float(sims[int(i)]), by_id[self._vec_ids[int(i)]])
                        for i in idx
                        if float(sims[int(i)]) > 0.0 and self._vec_ids[int(i)] in by_id
                    ]

        # Fallback compatível para BLOB sem NumPy ou linhas legadas JSON
        ranked: List[Tuple[float, Dict[str, Any]]] = []
        for row in self.db.get_embedded_chunks_sync(limit=-1):
            blob = row.pop("embedding_blob", None)
            r_model = row.pop("embedding_model", "")
            row.pop("embedding_dim", None)
            raw_json = row.pop("embedding_json", "")
            if blob:
                if embed_model and r_model != embed_model:
                    continue
                data = unpack_f32(blob)
            elif raw_json:
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        if embed_model and parsed.get("model") != embed_model:
                            continue
                        data = parsed["vec"]
                    elif embed_model:
                        continue
                    else:
                        data = parsed
                except (TypeError, KeyError, ValueError):
                    continue
            else:
                continue
            sim = _cosine_similarity(query_embedding, data)
            if sim > 0:
                ranked.append((sim, row))
        ranked.sort(key=lambda x: -x[0])
        return ranked[:top_k]

    def retrieve_sync(
        self,
        query: str,
        domain: str,
        max_tokens: Optional[int] = None,
        query_embedding: Optional[List[float]] = None,
        embed_model: Optional[str] = None,
    ) -> ContextBundle:
        budget = self.config.ctx_budget_tokens if max_tokens is None else max_tokens
        skill_budget = int(budget * 0.68)
        lesson_budget = budget - skill_budget

        candidates = self.db.search_knowledge_fts_sync(query, domain=domain, limit=8)

        if query_embedding:
            by_id = {c["chunk_id"]: c for c in candidates}
            scores = {k: 1 / (10 + i) for i, k in enumerate(by_id)}
            for i, (_, row) in enumerate(self._vector_topk_sync(query_embedding, embed_model, top_k=8)):
                k = row["chunk_id"]
                by_id[k] = row
                scores[k] = scores.get(k, 0) + 0.85 / (10 + i)
            candidates = [by_id[k] for k in sorted(scores, key=scores.get, reverse=True)]

        picked_skills: List[Dict[str, Any]] = []
        seen_sources = set()
        used_tokens = 0

        for c in candidates:
            if len(picked_skills) >= 2:
                break
            if c["source_id"] in seen_sources:
                continue
            rem_chars = (skill_budget - used_tokens) * 4
            if rem_chars < 60:
                break
            excerpt = c["content"].strip()[:rem_chars]
            toks = _estimate_tokens(excerpt)
            if used_tokens + toks > skill_budget and picked_skills:
                break
            seen_sources.add(c["source_id"])
            page = re.match(r"\[PDF p\. (\d+)\]", excerpt)
            picked_skills.append(
                {
                    "source_id": c["source_id"],
                    "source_type": c["source_type"],
                    "title": c["title"] + (f" · p. {page[1]}" if page else ""),
                    "domain": c["domain"],
                    "excerpt": excerpt,
                }
            )
            used_tokens += toks

        lesson_cands = self.db.search_lessons_fts_sync(query, domain=domain, limit=4)
        picked_lessons: List[Dict[str, Any]] = []
        lesson_used = 0
        for l in lesson_cands:
            if len(picked_lessons) >= 2:
                break
            rem_l_chars = min(320, (lesson_budget - lesson_used) * 4)
            if rem_l_chars < 40:
                break
            text = str(l["lesson"]).strip()[:rem_l_chars]
            toks = _estimate_tokens(text)
            if lesson_used + toks > lesson_budget and picked_lessons:
                break
            picked_lessons.append(
                {
                    "lesson_id": l["lesson_id"],
                    "title": l["title"],
                    "lesson": text,
                    "confidence": l["confidence"],
                    "status": l["status"],
                }
            )
            lesson_used += toks

        return ContextBundle(
            skills=picked_skills,
            lessons=picked_lessons,
            total_tokens_est=used_tokens + lesson_used,
        )
