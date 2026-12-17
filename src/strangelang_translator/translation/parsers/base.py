"""Modular NLP parser protocol and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from strangelang_translator.models.lexicon import UniversalPOS


@dataclass
class RawUDToken:
    """Parser-agnostic dependency token emitted by any NLPParserProtocol adapter."""

    token_id: int
    text: str
    lemma: str
    upos: UniversalPOS
    head_id: int
    dep_rel: str
    features: dict[str, str] = field(default_factory=dict)
    underspecified_features: list[str] = field(default_factory=list)


@dataclass
class RawUDParse:
    """Parser-agnostic parse result for one sentence."""

    tokens: list[RawUDToken]
    raw_text: str
    punctuation: str = "."
    sentence_type: str = "declarative"


class NLPParserProtocol(Protocol):
    """Protocol for swappable English/source-language UD dependency parsers."""

    def parse(self, text: str) -> list[RawUDParse]:
        ...


_PARSER_REGISTRY: dict[str, type] = {}


def register_parser(name: str, cls: type) -> None:
    _PARSER_REGISTRY[name.lower()] = cls


def get_parser(name: str = "spacy", **kwargs: Any) -> NLPParserProtocol:
    key = name.lower()
    if key not in _PARSER_REGISTRY:
        raise KeyError(f"Unknown NLP parser '{name}'. Registered: {sorted(_PARSER_REGISTRY.keys())}")
    filtered = {k: v for k, v in kwargs.items() if v is not None}
    return _PARSER_REGISTRY[key](**filtered)
