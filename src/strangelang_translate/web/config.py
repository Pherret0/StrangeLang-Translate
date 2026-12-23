"""Environment-driven configuration for the standalone StrangeLang Translate server."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    return default


def _default_packs_dir() -> Path:
    env_raw = os.environ.get("STRANGELANG_PACKS_DIR", "").strip()
    if env_raw:
        return Path(env_raw)
    local_packs = Path("./packs")
    if local_packs.exists():
        return local_packs
    return Path("/packs")


def _default_static_dir() -> Path | None:
    env_raw = os.environ.get("STRANGELANG_STATIC_DIR", "").strip()
    if env_raw:
        return Path(env_raw)
    repo_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if repo_dist.exists():
        return repo_dist
    pkg_dist = Path(__file__).resolve().parent / "static"
    if pkg_dist.exists():
        return pkg_dist
    return None


class TranslateWebConfig(BaseModel):
    """Runtime settings for the StrangeLang Translate FastAPI application."""

    packs_dir: Path = Path("./packs")
    allow_pack_upload: bool = True
    pack_idle_ttl_seconds: int = 1800
    max_uploaded_packs: int = 32
    max_pack_upload_mb: int = 25
    max_pack_uncompressed_mb: int = 100
    max_text_chars: int = 50000
    max_file_upload_mb: int = 2
    max_concurrent_translations: int = 4
    enable_live_kaikki: bool = True
    kaikki_offline_db: Path | None = None
    cache_dir: Path | None = None
    kaikki_session_rate_limit: int = 30
    kaikki_ip_rate_limit: int = 200
    kaikki_global_rps: float = 5.0
    admin_metrics_token: str | None = None
    trust_proxy_headers: bool = False
    static_dir: Path | None = None
    spacy_model: str = "en_core_web_md"
    spacy_model_explicit: bool = False
    trf_backend: str = "auto"
    local_desktop_mode: bool = False
    prewarm_parser: bool = False
    session_token: str | None = None
    initial_pack_paths: list[Path] = Field(default_factory=list)
    update_repo: str | None = "Pherret0/StrangeLang-Translate"

    @classmethod
    def from_env(cls) -> TranslateWebConfig:
        k_db_raw = os.environ.get("KAIKKI_OFFLINE_DB", "").strip()
        cache_raw = os.environ.get("STRANGELANG_CACHE_DIR", "").strip()
        token_raw = os.environ.get("ADMIN_METRICS_TOKEN", "").strip()
        model_raw = os.environ.get("STRANGELANG_SPACY_MODEL", "").strip()
        backend_raw = os.environ.get("STRANGELANG_TRF_BACKEND", "").strip().lower()
        return cls(
            packs_dir=_default_packs_dir(),
            allow_pack_upload=_parse_bool(os.environ.get("ALLOW_PACK_UPLOAD"), True),
            pack_idle_ttl_seconds=max(10, int(os.environ.get("PACK_IDLE_TTL_SECONDS", "1800"))),
            max_uploaded_packs=max(1, int(os.environ.get("MAX_UPLOADED_PACKS", "32"))),
            max_pack_upload_mb=max(1, int(os.environ.get("MAX_PACK_UPLOAD_MB", "25"))),
            max_pack_uncompressed_mb=max(1, int(os.environ.get("MAX_PACK_UNCOMPRESSED_MB", "100"))),
            max_text_chars=max(100, int(os.environ.get("MAX_TEXT_CHARS", "50000"))),
            max_file_upload_mb=max(1, int(os.environ.get("MAX_FILE_UPLOAD_MB", "2"))),
            max_concurrent_translations=max(1, int(os.environ.get("MAX_CONCURRENT_TRANSLATIONS", "4"))),
            enable_live_kaikki=_parse_bool(os.environ.get("ENABLE_LIVE_KAIKKI"), True),
            kaikki_offline_db=Path(k_db_raw) if k_db_raw else None,
            cache_dir=Path(cache_raw) if cache_raw else None,
            kaikki_session_rate_limit=max(0, int(os.environ.get("KAIKKI_SESSION_RATE_LIMIT", "30"))),
            kaikki_ip_rate_limit=max(0, int(os.environ.get("KAIKKI_IP_RATE_LIMIT", "200"))),
            kaikki_global_rps=max(0.1, float(os.environ.get("KAIKKI_GLOBAL_RPS", "5.0"))),
            admin_metrics_token=token_raw or None,
            trust_proxy_headers=_parse_bool(os.environ.get("TRUST_PROXY_HEADERS"), False),
            static_dir=_default_static_dir(),
            spacy_model=model_raw or "en_core_web_md",
            spacy_model_explicit=bool(model_raw),
            trf_backend=backend_raw or "auto",
        )
