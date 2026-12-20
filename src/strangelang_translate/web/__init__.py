"""FastAPI web server, ephemeral RAM pack store, and 3-tier rate limiter."""

from strangelang_translate.web.app import create_app
from strangelang_translate.web.config import TranslateWebConfig

__all__ = ["TranslateWebConfig", "create_app"]
