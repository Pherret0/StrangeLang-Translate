"""Abstract Morphosyntactic IR shared across English and all evolved conlangs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from strangelang_translator.models.lexicon import UniversalPOS


class TokenIR(BaseModel):
    """Language-neutral syntactic and semantic node inside SentenceIR."""

    token_id: int
    head_id: int = -1
    dep_rel: str = "root"
    concept_id: str
    pos: UniversalPOS
    features: dict[str, str] = Field(default_factory=dict)
    underspecified_features: list[str] = Field(default_factory=list)
    semantic_role: str | None = None
    source_span: str = ""
    proper_noun_literal: str | None = None
    forced_lexeme_id: str | None = None


class SentenceIR(BaseModel):
    """Language-neutral dependency tree + TAM/case/role features for a sentence."""

    tokens: list[TokenIR] = Field(default_factory=list)
    root_id: int = 0
    sentence_type: Literal["declarative", "interrogative", "imperative"] = "declarative"
    punctuation: str = "."
    raw_text: str = ""

    def children_of(self, head_id: int) -> list[TokenIR]:
        return [t for t in self.tokens if t.head_id == head_id]

    def by_id(self, token_id: int) -> TokenIR | None:
        for t in self.tokens:
            if t.token_id == token_id:
                return t
        return None
