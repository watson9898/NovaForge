"""Lock exclusivo cross-process para impedir disputa de GPU/RAM/índice entre CLI, chat e embeddings."""

from __future__ import annotations

import asyncio
import os
import re
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import AsyncIterator, Iterator, Optional

from .config import local_data

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class ResourceBusyError(RuntimeError):
    """Lançado quando outro processo NovaForge já detém o recurso solicitado."""


def _lock_path(name: str, base_dir: Optional[Path] = None) -> Path:
    root = (base_dir or (local_data() / "locks")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    safe = _SAFE_NAME_RE.sub("_", name).strip("_") or "default"
    return root / f"{safe}.lock"


def _try_flock(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_flock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass


@contextmanager
def process_lock(
    name: str,
    timeout: float = 0.0,
    *,
    base_dir: Optional[Path] = None,
    poll_interval: float = 0.1,
) -> Iterator[Path]:
    """Adquire um lock exclusivo de sistema operacional (liberado automaticamente em crash)."""
    path = _lock_path(name, base_dir=base_dir)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR)
    acquired = False
    try:
        # Garante ao menos 1 byte para msvcrt.locking no Windows
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if _try_flock(fd):
                acquired = True
                break
            if time.monotonic() >= deadline:
                raise ResourceBusyError(
                    f"Recurso '{name}' está em uso por outro processo NovaForge. "
                    "Encerre a outra sessão antes de continuar."
                )
            time.sleep(max(0.02, poll_interval))
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        yield path
    finally:
        if acquired:
            _unlock_flock(fd)
        os.close(fd)


@asynccontextmanager
async def async_process_lock(
    name: str,
    timeout: float = 0.0,
    *,
    base_dir: Optional[Path] = None,
    poll_interval: float = 0.1,
) -> AsyncIterator[Path]:
    """Versão assíncrona que não bloqueia o event loop durante espera."""
    path = _lock_path(name, base_dir=base_dir)
    fd = os.open(str(path), os.O_CREAT | os.O_RDWR)
    acquired = False
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if _try_flock(fd):
                acquired = True
                break
            if time.monotonic() >= deadline:
                raise ResourceBusyError(
                    f"Recurso '{name}' está em uso por outro processo NovaForge. "
                    "Encerre a outra sessão antes de continuar."
                )
            await asyncio.sleep(max(0.02, poll_interval))
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        except OSError:
            pass
        yield path
    finally:
        if acquired:
            _unlock_flock(fd)
        os.close(fd)
