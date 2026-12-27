"""Ferramentas locais de Filesystem seguro + Busca AST de código (inspirado em server-filesystem + Paparats)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List


def _ensure_within_root(root: Path, rel_path: str) -> Path:
    base = root.resolve()
    target = (base / rel_path).resolve()
    target.relative_to(base)  # levanta ValueError se tentar path traversal fora do root
    return target


def list_workspace_files(root: Path, subdir: str = ".", max_files: int = 40) -> List[str]:
    target = _ensure_within_root(root, subdir)
    if not target.is_dir():
        raise ValueError(f"Diretório não encontrado: {subdir}")
    out: List[str] = []
    for p in sorted(target.rglob("*")):
        if any(part.startswith(".") or part == "__pycache__" for part in p.parts):
            continue
        if p.is_file():
            out.append(str(p.relative_to(root.resolve())).replace("\\", "/"))
            if len(out) >= max_files:
                break
    return out


def read_workspace_file(root: Path, rel_path: str, max_chars: int = 6000) -> Dict[str, Any]:
    target = _ensure_within_root(root, rel_path)
    if not target.is_file():
        raise ValueError(f"Arquivo não encontrado: {rel_path}")
    text = target.read_text(encoding="utf-8", errors="replace")
    return {
        "path": str(target.relative_to(root.resolve())).replace("\\", "/"),
        "truncated": len(text) > max_chars,
        "content": text[:max_chars],
    }


def search_python_symbols(root: Path, query: str, max_hits: int = 20) -> List[Dict[str, Any]]:
    """Busca símbolos Python (classes e funções) via AST 100% offline."""
    q = query.strip().lower()
    if not q:
        return []
    base = root.resolve()
    hits: List[Dict[str, Any]] = []
    for py_file in sorted(base.rglob("*.py")):
        if any(part.startswith(".") or part == "__pycache__" for part in py_file.parts):
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        rel = str(py_file.relative_to(base)).replace("\\", "/")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if q in node.name.lower():
                    hits.append({
                        "file": rel,
                        "line": node.lineno,
                        "kind": "class" if isinstance(node, ast.ClassDef) else "function",
                        "name": node.name,
                    })
                    if len(hits) >= max_hits:
                        return hits
    return hits
