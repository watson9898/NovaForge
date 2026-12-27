"""Parser puro-Python ultra-leve de cabeçalhos GGUF v2/v3 (zero carregamento em RAM)."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional

GGUF_MAGIC = b"GGUF"
MAX_KV_ENTRIES = 4096
MAX_STRING_READ = 65536
MAX_ARRAY_SKIP = 2_000_000
MAX_ARRAY_DEPTH = 8

# Tipos escalares GGUF -> (struct format, byte size)
_SCALAR_TYPES: Dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9

# Mapeamento oficial GGML file_type -> quantização legível
_FILE_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "Q4_0_4_4",
    39: "Q4_0_4_8",
    40: "Q4_0_8_8",
}

_WANTED_SUFFIXES = (
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.size_label",
    "tokenizer.chat_template",
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
)


@dataclass(frozen=True)
class GGUFMetadata:
    version: int = 0
    architecture: str = "gguf"
    name: str = ""
    quantization: str = ""
    size_label: str = ""
    layer_count: int = 0
    context_length: int = 0
    embedding_length: int = 0
    head_count: int = 0
    head_count_kv: int = 0
    head_dim: int = 0
    has_chat_template: bool = False


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError("unexpected EOF while reading GGUF header")
    return data


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(f, 8))[0]


def _safe_seek_forward(f: BinaryIO, offset: int, file_size: int) -> None:
    pos = f.tell()
    if offset < 0 or pos + offset > file_size:
        raise EOFError("GGUF seek exceeds file size")
    f.seek(offset, os.SEEK_CUR)


def _read_string(f: BinaryIO, capture: bool, file_size: int) -> str:
    length = _read_u64(f)
    if length > 100_000_000 or f.tell() + length > file_size:
        raise ValueError("unreasonable GGUF string length")
    if not capture or length > MAX_STRING_READ:
        _safe_seek_forward(f, length, file_size)
        return ""
    return _read_exact(f, length).decode("utf-8", errors="ignore")


def _skip_or_read_value(f: BinaryIO, vtype: int, capture: bool, file_size: int, _depth: int = 0) -> Any:
    if _depth > MAX_ARRAY_DEPTH:
        raise ValueError("GGUF array nesting depth exceeded")

    if vtype in _SCALAR_TYPES:
        fmt, size = _SCALAR_TYPES[vtype]
        if not capture:
            _safe_seek_forward(f, size, file_size)
            return None
        return struct.unpack(fmt, _read_exact(f, size))[0]

    if vtype == _TYPE_STRING:
        return _read_string(f, capture=capture, file_size=file_size)

    if vtype == _TYPE_ARRAY:
        elem_type = struct.unpack("<I", _read_exact(f, 4))[0]
        count = _read_u64(f)
        if count > MAX_ARRAY_SKIP:
            raise ValueError("unreasonable GGUF array count")
        if elem_type in _SCALAR_TYPES:
            _, size = _SCALAR_TYPES[elem_type]
            _safe_seek_forward(f, count * size, file_size)
            return None
        if elem_type == _TYPE_STRING:
            for _ in range(count):
                slen = _read_u64(f)
                if slen > 100_000_000 or f.tell() + slen > file_size:
                    raise ValueError("unreasonable GGUF array string length")
                _safe_seek_forward(f, slen, file_size)
            return None
        if elem_type == _TYPE_ARRAY:
            for _ in range(count):
                _skip_or_read_value(f, _TYPE_ARRAY, capture=False, file_size=file_size, _depth=_depth + 1)
            return None
        raise ValueError(f"unknown GGUF array element type: {elem_type}")

    raise ValueError(f"unknown GGUF value type: {vtype}")


def is_valid_gguf(path: Path) -> bool:
    """Confirma magic bytes GGUF v2/v3 lendo apenas 8 bytes."""
    try:
        with path.open("rb") as f:
            head = f.read(8)
            if len(head) < 8 or head[:4] != GGUF_MAGIC:
                return False
            version = struct.unpack("<I", head[4:8])[0]
            return version in (2, 3)
    except OSError:
        return False


def parse_gguf_metadata(path: Path) -> Optional[GGUFMetadata]:
    """Lê apenas metadados essenciais do cabeçalho GGUF sem alocar tensores nem vocabulário."""
    try:
        file_size = path.stat().st_size
        if file_size < 24:
            return None
        with path.open("rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                return None
            version = struct.unpack("<I", _read_exact(f, 4))[0]
            if version not in (2, 3):
                return None
            _tensor_count = _read_u64(f)
            kv_count = _read_u64(f)
            if kv_count > MAX_KV_ENTRIES:
                kv_count = MAX_KV_ENTRIES

            kv: Dict[str, Any] = {}
            for _ in range(kv_count):
                key = _read_string(f, capture=True, file_size=file_size)
                vtype = struct.unpack("<I", _read_exact(f, 4))[0]
                wanted = any(key == s or key.endswith(s) for s in _WANTED_SUFFIXES)
                if key == "tokenizer.chat_template":
                    _skip_or_read_value(f, vtype, capture=False, file_size=file_size)
                    kv[key] = True
                else:
                    val = _skip_or_read_value(f, vtype, capture=wanted, file_size=file_size)
                    if wanted and val is not None:
                        kv[key] = val

            arch = str(kv.get("general.architecture") or "gguf")
            ftype_raw = kv.get("general.file_type")
            quant = (
                _FILE_TYPE_NAMES.get(int(ftype_raw), f"FT_{ftype_raw}")
                if isinstance(ftype_raw, int) and not isinstance(ftype_raw, bool)
                else ""
            )

            def _int_key(suffix: str) -> int:
                val = kv.get(f"{arch}.{suffix}")
                if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                    return val
                return 0

            embd = _int_key("embedding_length")
            head_count = _int_key("attention.head_count")
            head_count_kv = _int_key("attention.head_count_kv") or head_count
            key_len = _int_key("attention.key_length")
            val_len = _int_key("attention.value_length")
            if key_len > 0 or val_len > 0:
                head_dim = max(key_len, val_len)
            elif embd > 0 and head_count > 0:
                head_dim = embd // head_count
            else:
                head_dim = 0

            return GGUFMetadata(
                version=version,
                architecture=arch,
                name=str(kv.get("general.name") or ""),
                quantization=quant,
                size_label=str(kv.get("general.size_label") or ""),
                layer_count=_int_key("block_count"),
                context_length=_int_key("context_length"),
                embedding_length=embd,
                head_count=head_count,
                head_count_kv=head_count_kv,
                head_dim=head_dim,
                has_chat_template=bool(kv.get("tokenizer.chat_template", False)),
            )
    except (OSError, EOFError, struct.error, ValueError, RecursionError):
        return None
