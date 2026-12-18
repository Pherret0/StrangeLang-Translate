"""Modular parser adapters."""

from strangelang_translator.translation.parsers.base import (
    NLPParserProtocol,
    RawUDParse,
    RawUDToken,
    get_parser,
    register_parser,
)
from strangelang_translator.translation.parsers.spacy_adapter import (
    SPACY_PARSER_CATALOGUE,
    SpacyParserAdapter,
    list_spacy_parser_options,
    peek_spacy_backend,
    resolve_default_spacy_model,
    spacy_model_is_installed,
)

__all__ = [
    "NLPParserProtocol",
    "RawUDParse",
    "RawUDToken",
    "SPACY_PARSER_CATALOGUE",
    "SpacyParserAdapter",
    "get_parser",
    "list_spacy_parser_options",
    "peek_spacy_backend",
    "register_parser",
    "resolve_default_spacy_model",
    "spacy_model_is_installed",
]
