"""Descoberta segura e zero-copy de modelos GGUF (Ollama v1/v2 + pasta local)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .gguf import GGUFMetadata, parse_gguf_metadata

SAFE_DIGEST_RE = re.compile(r"^sha256:[a-f0-9]{64}$")
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_LIST_PARAMS = {"stop"}


@dataclass(frozen=True)
class ModelEntry:
    name: str
    path: Path
    size_bytes: int
    digest: str
    source: str  # "ollama" | "local"
    modified_at: str
    system: str = ""
    template: str = ""
    family: str = "gguf"
    parameter_size: str = ""
    quantization_level: str = ""
    layer_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    head_count: int = 0
    head_count_kv: int = 0
    head_dim: int = 0
    default_params: Dict[str, Any] = field(default_factory=dict)

    def to_ollama_tag(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "model": self.name,
            "modified_at": self.modified_at,
            "size": self.size_bytes,
            "digest": self.digest.replace("sha256:", ""),
            "details": {
                "parent_model": "",
                "format": "gguf",
                "family": self.family,
                "families": [self.family],
                "parameter_size": self.parameter_size,
                "quantization_level": self.quantization_level,
            },
        }

    def to_model_info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "general.architecture": self.family,
            "general.file_type": self.quantization_level,
            "novallm.source": self.source,
            "novallm.size_bytes": self.size_bytes,
        }
        if self.layer_count > 0:
            info[f"{self.family}.block_count"] = self.layer_count
        if self.context_length > 0:
            info[f"{self.family}.context_length"] = self.context_length
        if self.embedding_length > 0:
            info[f"{self.family}.embedding_length"] = self.embedding_length
        if self.head_count > 0:
            info[f"{self.family}.attention.head_count"] = self.head_count
        if self.head_count_kv > 0:
            info[f"{self.family}.attention.head_count_kv"] = self.head_count_kv
        if self.head_dim > 0:
            info[f"{self.family}.attention.key_length"] = self.head_dim
        return info


def _normalize_ollama_params(raw_params: Dict[str, Any]) -> Dict[str, Any]:
    """Normaliza layer application/vnd.ollama.image.params (Ollama v1 usa listas de 1 elem; v2 usa escalares)."""
    normalized: Dict[str, Any] = {}
    for k, v in raw_params.items():
        if k in _LIST_PARAMS:
            if isinstance(v, list):
                normalized[k] = [str(x) for x in v if x is not None]
            elif v is not None:
                normalized[k] = [str(v)]
            continue
        if isinstance(v, list):
            if len(v) == 1:
                normalized[k] = v[0]
            elif len(v) > 1:
                normalized[k] = v[-1]
        else:
            normalized[k] = v
    return normalized


def _detect_ollama_models_dir() -> Path:
    """Resolve diretório de modelos do Ollama mesmo quando USERPROFILE/HOME foi redirecionado."""
    env_dir = os.environ.get("OLLAMA_MODELS")
    if env_dir:
        return Path(env_dir)

    candidates: List[Path] = [Path.home() / ".ollama" / "models"]

    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        real_profile = Path(local_app).parent.parent
        candidates.append(real_profile / ".ollama" / "models")

    homedrive = os.environ.get("HOMEDRIVE")
    homepath = os.environ.get("HOMEPATH")
    if homedrive and homepath:
        candidates.append(Path(f"{homedrive}{homepath}") / ".ollama" / "models")

    for cand in candidates:
        if (cand / "blobs").is_dir():
            return cand
    return candidates[0]


def _safe_blob_path(blobs_dir: Path, digest: str) -> Optional[Path]:
    """Valida digest sha256 e garante que o caminho final fique dentro de blobs_dir."""
    if not SAFE_DIGEST_RE.match(digest):
        return None
    filename = digest.replace(":", "-")
    try:
        root = blobs_dir.resolve()
        candidate = (blobs_dir / filename).resolve()
        candidate.relative_to(root)
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_file() else None


def _iso_mtime(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _read_small_text(blobs_dir: Path, digest: str, max_bytes: int = 32768) -> str:
    blob = _safe_blob_path(blobs_dir, digest)
    if not blob:
        return ""
    try:
        if blob.stat().st_size > max_bytes:
            return ""
        return blob.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _local_digest(path: Path, stat: os.stat_result) -> str:
    raw = f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


class ModelRegistry:
    """Mantém índice leve de modelos GGUF locais + Ollama (v1 e v2) com cache TTL e metadados reais."""

    def __init__(
        self,
        local_models_dir: Optional[Path] = None,
        ollama_dir: Optional[Path] = None,
        cache_ttl_seconds: float = 15.0,
    ) -> None:
        self.local_models_dir = (
            Path(local_models_dir)
            if local_models_dir is not None
            else Path(__file__).resolve().parents[2] / "models"
        )
        self.ollama_dir = Path(ollama_dir) if ollama_dir is not None else _detect_ollama_models_dir()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._last_scan: float = 0.0
        self._models: Dict[str, ModelEntry] = {}
        self._gguf_meta_cache: Dict[tuple[str, int, int], Optional[GGUFMetadata]] = {}
        self.refresh()

    def _get_gguf_meta(self, path: Path, stat: os.stat_result) -> Optional[GGUFMetadata]:
        """Consulta cache em memória antes de abrir o arquivo (evita I/O redundante no event loop)."""
        key = (str(path), stat.st_size, int(stat.st_mtime))
        if key not in self._gguf_meta_cache:
            self._gguf_meta_cache[key] = parse_gguf_metadata(path)
        return self._gguf_meta_cache[key]

    def refresh_if_stale(self) -> None:
        if (time.monotonic() - self._last_scan) >= self.cache_ttl_seconds:
            self.refresh()

    def refresh(self) -> None:
        found: Dict[str, ModelEntry] = {}
        self._scan_ollama(found)
        self._scan_local_gguf(found)
        self._models = found
        self._last_scan = time.monotonic()

    def _extract_manifest_name(self, rel_parts: tuple[str, ...]) -> Optional[str]:
        if len(rel_parts) >= 4 and rel_parts[0] in ("registry.ollama.ai", "ollama.com") and rel_parts[1] == "library":
            return f"{rel_parts[2]}:{rel_parts[3]}"
        if len(rel_parts) >= 3:
            return f"{'/'.join(rel_parts[:-1])}:{rel_parts[-1]}"
        return None

    def _scan_ollama(self, target: Dict[str, ModelEntry]) -> None:
        blobs_dir = self.ollama_dir / "blobs"
        if not blobs_dir.is_dir():
            return

        manifest_roots = [
            self.ollama_dir / "manifests",
            self.ollama_dir / "manifests-v2",
        ]
        for manifests_root in manifest_roots:
            if not manifests_root.is_dir():
                continue
            root_resolved = manifests_root.resolve()
            for manifest_file in manifests_root.rglob("*"):
                if not manifest_file.is_file():
                    continue
                try:
                    resolved_manifest = manifest_file.resolve()
                    resolved_manifest.relative_to(root_resolved)
                    rel = manifest_file.relative_to(manifests_root).parts
                    name = self._extract_manifest_name(rel)
                    if not name or not MODEL_NAME_RE.match(name):
                        continue

                    data = json.loads(resolved_manifest.read_text(encoding="utf-8"))
                    layers = data.get("layers", [])
                    model_layer = next(
                        (l for l in layers if l.get("mediaType") == "application/vnd.ollama.image.model"),
                        None,
                    )
                    if not model_layer:
                        continue

                    digest = str(model_layer.get("digest", ""))
                    blob_path = _safe_blob_path(blobs_dir, digest)
                    if not blob_path:
                        continue

                    st = blob_path.stat()
                    gguf_meta = self._get_gguf_meta(blob_path, st)
                    if gguf_meta is None:
                        continue

                    system_text = ""
                    template_text = ""
                    default_params: Dict[str, Any] = {}
                    for layer in layers:
                        mt = layer.get("mediaType")
                        d = str(layer.get("digest", ""))
                        if mt == "application/vnd.ollama.image.system":
                            system_text = _read_small_text(blobs_dir, d)
                        elif mt == "application/vnd.ollama.image.template":
                            template_text = _read_small_text(blobs_dir, d)
                        elif mt == "application/vnd.ollama.image.params":
                            raw_params = _read_small_text(blobs_dir, d)
                            if raw_params:
                                try:
                                    parsed = json.loads(raw_params)
                                    if isinstance(parsed, dict):
                                        default_params = _normalize_ollama_params(parsed)
                                except json.JSONDecodeError:
                                    pass

                    cfg_layer = data.get("config", {})
                    cfg_text = _read_small_text(blobs_dir, str(cfg_layer.get("digest", "")))
                    family = "gguf"
                    param_size = ""
                    quant = ""
                    if cfg_text:
                        try:
                            cfg = json.loads(cfg_text)
                            family = str(cfg.get("model_family") or cfg.get("model_type") or "gguf")
                            param_size = str(cfg.get("model_type") or "")
                            quant = str(cfg.get("file_type") or "")
                        except json.JSONDecodeError:
                            pass

                    if family == "gguf" and gguf_meta.architecture:
                        family = gguf_meta.architecture
                    if not quant and gguf_meta.quantization:
                        quant = gguf_meta.quantization
                    if not param_size and gguf_meta.size_label:
                        param_size = gguf_meta.size_label

                    target[name] = ModelEntry(
                        name=name,
                        path=blob_path,
                        size_bytes=st.st_size,
                        digest=digest,
                        source="ollama",
                        modified_at=_iso_mtime(resolved_manifest),
                        system=system_text,
                        template=template_text,
                        family=family,
                        parameter_size=param_size,
                        quantization_level=quant,
                        layer_count=gguf_meta.layer_count,
                        context_length=gguf_meta.context_length,
                        embedding_length=gguf_meta.embedding_length,
                        head_count=gguf_meta.head_count,
                        head_count_kv=gguf_meta.head_count_kv,
                        head_dim=gguf_meta.head_dim,
                        default_params=default_params,
                    )
                except (OSError, json.JSONDecodeError, ValueError):
                    continue

    def _scan_local_gguf(self, target: Dict[str, ModelEntry]) -> None:
        if not self.local_models_dir.is_dir():
            return
        root_resolved = self.local_models_dir.resolve()
        for gguf in self.local_models_dir.rglob("*.gguf"):
            if not gguf.is_file():
                continue
            try:
                resolved = gguf.resolve()
                rel = resolved.relative_to(root_resolved)
            except (OSError, ValueError):
                continue

            st = resolved.stat()
            meta = self._get_gguf_meta(resolved, st)
            if meta is None:
                continue

            rel_no_ext = rel.with_suffix("").as_posix().lower()
            name = rel_no_ext.replace(" ", "-")
            if not MODEL_NAME_RE.match(name):
                continue

            target[name] = ModelEntry(
                name=name,
                path=resolved,
                size_bytes=st.st_size,
                digest=_local_digest(resolved, st),
                source="local",
                modified_at=_iso_mtime(resolved),
                family=meta.architecture,
                parameter_size=meta.size_label,
                quantization_level=meta.quantization,
                layer_count=meta.layer_count,
                context_length=meta.context_length,
                embedding_length=meta.embedding_length,
                head_count=meta.head_count,
                head_count_kv=meta.head_count_kv,
                head_dim=meta.head_dim,
            )

    def list_models(self) -> List[ModelEntry]:
        return sorted(self._models.values(), key=lambda m: m.name)

    def resolve(self, name: str) -> Optional[ModelEntry]:
        if not name or not MODEL_NAME_RE.match(name):
            return None
        self.refresh_if_stale()
        if name in self._models:
            return self._models[name]
        if ":" not in name and f"{name}:latest" in self._models:
            return self._models[f"{name}:latest"]
        if name.endswith(":latest"):
            bare = name[:-7]
            if bare in self._models:
                return self._models[bare]
        return None
