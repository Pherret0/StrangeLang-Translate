"""Lexicon and etymology domain models."""

from __future__ import annotations

import warnings
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator

from strangelang_translate.models.segment import parse_segment

UniversalPOS = Literal[
    "NOUN",
    "VERB",
    "ADJ",
    "ADV",
    "PRON",
    "DET",
    "ADP",
    "AUX",
    "CCONJ",
    "SCONJ",
    "PART",
    "NUM",
    "PROPN",
    "INTJ",
    "IDEO",
]

LexicalRegister = Literal["colloquial", "neutral", "formal", "conservative", "archaic"]


def serialise_feature_key(features: dict[str, str]) -> str:
    """Serialise feature dict deterministically as 'Case=Nom|Number=Sing'."""
    if not features:
        return ""
    return "|".join(f"{k}={features[k]}" for k in sorted(features.keys()))


def parse_feature_key(key: str) -> dict[str, str]:
    """Parse canonical feature string back into a dict."""
    if not key:
        return {}
    out: dict[str, str] = {}
    for part in key.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out


class EtymologyStep(BaseModel):
    """Provenance record for one diachronic or borrowing event on a lexeme."""

    node_id: str
    checkpoint: int
    ipa_form: str
    change_summary: str
    donor_node_id: str | None = None
    donor_source: str | None = None
    contact_type: str | None = None


with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message='Field name "register" in "Lexeme" shadows an attribute in parent "BaseModel"',
        category=UserWarning,
    )

    class Lexeme(BaseModel):
        """A single lexical entry with IPA stem, concepts, paradigms, and etymology."""

        lexeme_id: str
        ipa: list[str]
        pos: UniversalPOS
        concepts: list[str] = Field(default_factory=list)
        inflection_class: str = "default"
        inherent_features: dict[str, str] = Field(default_factory=dict)
        irregular_forms: dict[str, list[str]] = Field(default_factory=dict)
        forms: dict[str, list[str]] = Field(default_factory=dict)
        form_boundaries: dict[str, list[int]] = Field(default_factory=dict)
        form_prefix_lens: dict[str, int] = Field(default_factory=dict)
        prosody_accent: str | None = None
        form_accents: dict[str, str] = Field(default_factory=dict)
        is_irregular_relic: bool = False
        auto_assigned_class_candidates: list[str] = Field(default_factory=list)
        frequency: float = 4.0
        domains: list[str] = Field(default_factory=list)
        register: LexicalRegister = "neutral"
        grammaticalised_into: list[str] = Field(
            default_factory=list,
            validation_alias=AliasChoices("grammaticalised_into", "grammaticalized_into"),
        )
        historical_spelling: str | None = None
        historical_irregular_spellings: dict[str, str] = Field(default_factory=dict)
        historical_base_ipa: list[str] | None = None
        en_surface: str | None = None
        en_plural: str | None = None
        en_past: str | None = None
        en_participle: str | None = None
        etymology: list[EtymologyStep] = Field(default_factory=list)

        @field_validator("ipa", mode="before")
        @classmethod
        def _normalise_lex_ipa(cls, value: Any) -> Any:
            if isinstance(value, list):
                return [
                    parse_segment(p).canonical_str(include_prosody=True)
                    if isinstance(p, str) and p
                    else p
                    for p in value
                ]
            return value

        @field_validator("irregular_forms", "forms", mode="before")
        @classmethod
        def _normalise_form_maps(cls, value: Any) -> Any:
            if isinstance(value, dict):
                return {
                    k: (
                        [
                            parse_segment(p).canonical_str(include_prosody=True)
                            if isinstance(p, str) and p
                            else p
                            for p in v
                        ]
                        if isinstance(v, list)
                        else v
                    )
                    for k, v in value.items()
                }
            return value
