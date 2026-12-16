"""FastAPI web server, ephemeral RAM pack store, and 3-tier rate limiter."""

from strangelang_translator.web.app import create_app
from strangelang_translator.web.config import TranslatorWebConfig

__all__ = ["TranslatorWebConfig", "create_app"]
