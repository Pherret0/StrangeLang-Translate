"""Three-layer Kaikki rate limiter (session -> IP -> global) with JSON stdout telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import sys
import threading
import time
from collections import deque
from typing import Callable


def _build_json_stdout_logger(name: str = "strangelang_translator.telemetry") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class KaikkiRateLimiter:
    """Thread-safe 3-tier rate limiter protecting live Kaikki lookups without requiring logins."""

    def __init__(
        self,
        session_limit: int = 30,
        ip_limit: int = 200,
        global_rps: float = 5.0,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.session_limit = session_limit
        self.ip_limit = ip_limit
        self.global_rps = max(0.1, float(global_rps))
        self.window_seconds = window_seconds
        self._clock = clock or time.monotonic
        self._logger = logger or _build_json_stdout_logger()
        self._salt = secrets.token_hex(16)
        self._lock = threading.RLock()

        self._session_windows: dict[str, deque[float]] = {}
        self._ip_windows: dict[str, deque[float]] = {}
        self._global_tokens: float = max(1.0, self.global_rps)
        self._global_capacity: float = max(1.0, self.global_rps)
        self._last_refill: float = self._clock()

        self.hits_by_tier: dict[str, int] = {"session": 0, "ip": 0, "global": 0}
        self.allowed_calls: int = 0
        self.offline_stale_hits: int = 0
        self._offline_stale_words: list[str] = []

    def _hash_id(self, raw: str) -> str:
        return hashlib.sha256(f"{self._salt}:{raw}".encode("utf-8")).hexdigest()[:12]

    def _prune_window(self, dq: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _log_event(self, payload: dict[str, object]) -> None:
        self._logger.info(json.dumps(payload, ensure_ascii=False))

    def check_and_consume(
        self,
        session_id: str,
        client_ip: str,
        pack_id: str,
        word: str,
    ) -> tuple[bool, str | None]:
        """Attempt to consume 1 live-Kaikki lookup unit across session, IP, and global caps."""
        now = self._clock()
        s_hash = self._hash_id(session_id)
        ip_hash = self._hash_id(client_ip)

        with self._lock:
            # 1. Layer 1: anonymous session cookie cap (isolates users sharing a VPN exit node)
            s_dq = self._session_windows.setdefault(session_id, deque())
            self._prune_window(s_dq, now)
            if self.session_limit <= 0 or len(s_dq) >= self.session_limit:
                self.hits_by_tier["session"] += 1
                self._log_event(
                    {
                        "event": "kaikki_rate_limit_hit",
                        "tier": "session",
                        "pack_id": pack_id,
                        "word": word,
                        "session_hash": s_hash,
                        "ip_hash": ip_hash,
                        "limit": self.session_limit,
                        "window_seconds": self.window_seconds,
                        "fallback": "cmudict",
                    }
                )
                return False, "session"

            # 2. Layer 2: generous per-IP backstop against cookie-discarding scrapers
            ip_dq = self._ip_windows.setdefault(client_ip, deque())
            self._prune_window(ip_dq, now)
            if self.ip_limit <= 0 or len(ip_dq) >= self.ip_limit:
                self.hits_by_tier["ip"] += 1
                self._log_event(
                    {
                        "event": "kaikki_rate_limit_hit",
                        "tier": "ip",
                        "pack_id": pack_id,
                        "word": word,
                        "session_hash": s_hash,
                        "ip_hash": ip_hash,
                        "limit": self.ip_limit,
                        "window_seconds": self.window_seconds,
                        "fallback": "cmudict",
                    }
                )
                return False, "ip"

            # 3. Layer 3: global outbound politeness token bucket
            elapsed = max(0.0, now - self._last_refill)
            self._last_refill = now
            self._global_tokens = min(
                self._global_capacity, self._global_tokens + elapsed * self.global_rps
            )
            if self._global_tokens < 1.0:
                self.hits_by_tier["global"] += 1
                self._log_event(
                    {
                        "event": "kaikki_rate_limit_hit",
                        "tier": "global",
                        "pack_id": pack_id,
                        "word": word,
                        "session_hash": s_hash,
                        "ip_hash": ip_hash,
                        "global_rps": self.global_rps,
                        "fallback": "cmudict",
                    }
                )
                return False, "global"

            self._global_tokens -= 1.0
            s_dq.append(now)
            ip_dq.append(now)
            self.allowed_calls += 1
            return True, None

    def record_offline_stale_hit(
        self,
        pack_id: str,
        word: str,
        lookup: str,
        offline_db: str = "",
    ) -> None:
        """Record & log a word that missed the mounted offline Kaikki index but resolved live."""
        with self._lock:
            self.offline_stale_hits += 1
            if word not in self._offline_stale_words and len(self._offline_stale_words) < 50:
                self._offline_stale_words.append(word)
            total_stale = self.offline_stale_hits
        self._log_event(
            {
                "event": "kaikki_offline_stale_miss",
                "pack_id": pack_id,
                "word": word,
                "lookup": lookup,
                "offline_db": offline_db,
                "total_stale_hits": total_stale,
                "hint": "Word missed local offline Kaikki index but resolved on live kaikki.org; consider rebuilding kaikki_en.sqlite.",
            }
        )

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "allowed_calls": self.allowed_calls,
                "hits_by_tier": dict(self.hits_by_tier),
                "total_hits": sum(self.hits_by_tier.values()),
                "active_sessions_tracked": len(self._session_windows),
                "active_ips_tracked": len(self._ip_windows),
                "offline_stale_hits": self.offline_stale_hits,
                "offline_stale_sample_words": list(self._offline_stale_words),
                "offline_update_recommended": self.offline_stale_hits > 0,
            }
