"""Modular parser adapters."""

from strangelang_translator.translation.parsers.base import NLPParserProtocol, RawUDParse, RawUDToken, get_parser, register_parser
from strangelang_translator.translation.parsers.spacy_adapter import SpacyParserAdapter

__all__ = [
    "NLPParserProtocol",
    "RawUDParse",
    "RawUDToken",
    "SpacyParserAdapter",
    "get_parser",
    "register_parser",
]
