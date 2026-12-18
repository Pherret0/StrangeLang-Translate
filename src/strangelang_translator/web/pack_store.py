"""Server pack loader and strictly in-RAM session-scoped LRU/TTL ephemeral pack store."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from strangelang_translator.models.lexicon import LexicalRegister
from strangelang_translator.pack.loader import CompiledSlangBundle
from strangelang_translator.translation.pipeline import TranslationService
from strangelang_translator.web.config import TranslatorWebConfig


def _build_pack_logger() -> logging.Logger:
    logger = logging.getLogger("strangelang_translator.pack_store")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class PackNotFoundError(KeyError):
    """Raised when a pack ID does not exist or belongs to another session."""


class PackExpiredError(RuntimeError):
    """Raised when an ephemeral uploaded pack was evicted due to idle TTL or LRU limit."""


@dataclass
class LoadedPackEntry:
    pack_id: str
    source: str  # "server" | "ephemeral" | "local"
    filename: str
    bundle: CompiledSlangBundle
    service: TranslationService
    source_path: str | None = None
    session_id: str | None = None
    last_accessed: float = 0.0


class PackStore:
    """Manages read-only server packs and isolated RAM-only ephemeral visitor uploads."""

    def __init__(
        self,
        config: TranslatorWebConfig,
        clock: Callable[[], float] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self._clock = clock or time.monotonic
        self._logger = logger or _build_pack_logger()
        self._lock = threading.RLock()

        self._server_packs: dict[str, LoadedPackEntry] = {}
        self._local_packs: OrderedDict[str, LoadedPackEntry] = OrderedDict()
        self._ephemeral_packs: OrderedDict[str, LoadedPackEntry] = OrderedDict()
        self._expired_by_session: dict[str, deque[str]] = {}
        self.evictions_by_reason: dict[str, int] = {"ttl": 0, "lru": 0, "deleted": 0}

        self.reload_server_packs()
        for pack_path in getattr(config, "initial_pack_paths", ()):
            try:
                p = Path(pack_path)
                if p.is_file():
                    self.add_local_pack(p)
            except Exception as exc:  # noqa: BLE001 - skip missing/corrupt persisted local paths on startup
                self._logger.warning(f"Skipping local pack {pack_path}: {exc}")

    def _make_service(self, bundle: CompiledSlangBundle) -> TranslationService:
        return bundle.create_translation_service(
            parser_model=self.config.spacy_model,
            trf_backend=self.config.trf_backend,
            kaikki_offline_db=self.config.kaikki_offline_db,
            allow_live_kaikki=self.config.enable_live_kaikki,
            cache_dir=self.config.cache_dir,
        )

    def reload_server_packs(self) -> int:
        packs_dir = self.config.packs_dir
        loaded: dict[str, LoadedPackEntry] = {}
        if packs_dir.exists() and packs_dir.is_dir():
            for path in sorted(packs_dir.glob("*.slang")):
                bundle = CompiledSlangBundle.load(
                    path,
                    max_uncompressed_bytes=self.config.max_pack_uncompressed_mb * 1024 * 1024,
                )
                pid = f"srv:{path.stem}"
                loaded[pid] = LoadedPackEntry(
                    pack_id=pid,
                    source="server",
                    filename=path.name,
                    bundle=bundle,
                    service=self._make_service(bundle),
                    last_accessed=self._clock(),
                )
        with self._lock:
            self._server_packs = loaded
            return len(loaded)

    def server_pack_count(self) -> int:
        with self._lock:
            return len(self._server_packs)

    def add_local_pack(self, path: Path) -> LoadedPackEntry:
        """Load and pin a local-disc ``.slang`` file in desktop mode."""
        resolved = Path(path).expanduser().resolve()
        bundle = CompiledSlangBundle.load(
            resolved,
            max_uncompressed_bytes=self.config.max_pack_uncompressed_mb * 1024 * 1024,
        )
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:12]
        pid = f"loc:{digest}"
        entry = LoadedPackEntry(
            pack_id=pid,
            source="local",
            filename=resolved.name,
            source_path=str(resolved),
            bundle=bundle,
            service=self._make_service(bundle),
            last_accessed=self._clock(),
        )
        with self._lock:
            old = self._local_packs.get(pid)
            if old is not None:
                old.service.pronunciation_resolver.close()
            self._local_packs[pid] = entry
        return entry

    def remove_local_pack(self, pack_id: str) -> str | None:
        """Unpin a local-disc pack by ID, returning its file path if removed."""
        with self._lock:
            entry = self._local_packs.pop(pack_id, None)
            if entry is None:
                return None
            entry.service.pronunciation_resolver.close()
            return entry.source_path

    def rebuild_services(self) -> None:
        """Rebuild TranslationService objects across all loaded packs after parser/dictionary changes."""
        with self._lock:
            for collection in (self._server_packs, self._local_packs, self._ephemeral_packs):
                for entry in collection.values():
                    entry.service.pronunciation_resolver.close()
                    entry.service = self._make_service(entry.bundle)

    def _record_expired(self, session_id: str, pack_id: str, reason: str) -> None:
        self.evictions_by_reason[reason] = self.evictions_by_reason.get(reason, 0) + 1
        dq = self._expired_by_session.setdefault(session_id, deque(maxlen=64))
        if pack_id not in dq:
            dq.append(pack_id)
        self._logger.info(
            json.dumps(
                {
                    "event": "ephemeral_pack_evicted",
                    "reason": reason,
                    "pack_id": pack_id,
                }
            )
        )

    def evict_expired(self) -> int:
        """Evict idle ephemeral packs exceeding ``pack_idle_ttl_seconds`` from RAM."""
        now = self._clock()
        ttl = self.config.pack_idle_ttl_seconds
        evicted = 0
        with self._lock:
            stale_ids = [
                pid
                for pid, entry in self._ephemeral_packs.items()
                if (now - entry.last_accessed) > ttl
            ]
            for pid in stale_ids:
                entry = self._ephemeral_packs.pop(pid)
                if entry.session_id:
                    self._record_expired(entry.session_id, pid, "ttl")
                evicted += 1
        return evicted

    def add_ephemeral_pack(
        self,
        session_id: str,
        filename: str,
        raw_bytes: bytes,
    ) -> LoadedPackEntry:
        """Load uploaded `.slang` bytes strictly into server RAM (zero disk writes)."""
        bundle = CompiledSlangBundle.load_bytes(
            raw_bytes,
            label=filename or "uploaded.slang",
            max_uncompressed_bytes=self.config.max_pack_uncompressed_mb * 1024 * 1024,
        )
        now = self._clock()
        pid = f"up:{secrets.token_urlsafe(9)}"
        entry = LoadedPackEntry(
            pack_id=pid,
            source="ephemeral",
            filename=filename or "uploaded.slang",
            bundle=bundle,
            service=self._make_service(bundle),
            session_id=session_id,
            last_accessed=now,
        )
        with self._lock:
            self.evict_expired()
            while len(self._ephemeral_packs) >= self.config.max_uploaded_packs:
                old_pid, old_entry = self._ephemeral_packs.popitem(last=False)
                if old_entry.session_id:
                    self._record_expired(old_entry.session_id, old_pid, "lru")
            self._ephemeral_packs[pid] = entry
        return entry

    def delete_ephemeral_pack(self, session_id: str, pack_id: str) -> bool:
        with self._lock:
            entry = self._ephemeral_packs.get(pack_id)
            if entry is None or entry.session_id != session_id:
                return False
            self._ephemeral_packs.pop(pack_id)
            self.evictions_by_reason["deleted"] += 1
            return True

    def list_for_session(self, session_id: str) -> list[LoadedPackEntry]:
        with self._lock:
            self.evict_expired()
            out = list(self._server_packs.values())
            out.extend(self._local_packs.values())
            for entry in self._ephemeral_packs.values():
                if entry.session_id == session_id:
                    out.append(entry)
            return out

    def get_for_session(self, session_id: str, pack_id: str) -> LoadedPackEntry:
        with self._lock:
            self.evict_expired()
            srv = self._server_packs.get(pack_id)
            if srv is not None:
                return srv
            loc = self._local_packs.get(pack_id)
            if loc is not None:
                return loc
            eph = self._ephemeral_packs.get(pack_id)
            if eph is not None:
                if eph.session_id != session_id:
                    raise PackNotFoundError(pack_id)
                eph.last_accessed = self._clock()
                self._ephemeral_packs.move_to_end(pack_id)
                return eph
            if pack_id in self._expired_by_session.get(session_id, ()):
                raise PackExpiredError(pack_id)
            raise PackNotFoundError(pack_id)

    def metrics_snapshot(self) -> dict[str, object]:
        with self._lock:
            self.evict_expired()
            return {
                "server_packs": len(self._server_packs),
                "local_packs": len(self._local_packs),
                "active_ephemeral_packs": len(self._ephemeral_packs),
                "evictions": dict(self.evictions_by_reason),
            }


def available_registers_for_state(entry: LoadedPackEntry, node_id: str) -> list[LexicalRegister]:
    st = entry.bundle.languages.get(node_id)
    if st is None:
        return ["neutral"]
    regs = sorted({lx.register for lx in st.lexicon.values()})
    return regs or ["neutral"]
