"""Semantic override models replacing probabilistic drift graphs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from strangelang_translator.models.lexicon import UniversalPOS


class SemanticOverride(BaseModel):
    """Explicit semantic, phrasal, or coinage override registered at a language node."""

    override_id: str
    kind: Literal["concept_remap", "calque_phrase", "coinage"] = "concept_remap"
    source_concept: str
    target_lexeme_id: str | None = None
    narrow_previous: bool = False
    calque_template: list[str] = Field(default_factory=list)
    coined_ipa: list[str] = Field(default_factory=list)
    coined_pos: UniversalPOS | None = None
    coined_inflection_class: str = "default"
    note: str = ""


class NodeOverridesFile(BaseModel):
    """Schema for a node's overrides.yaml file."""

    overrides: list[SemanticOverride] = Field(default_factory=list)
    dismissed_suggestions: list[str] = Field(default_factory=list)
