"""Aggregate LanguageState model representing a language at a DAG checkpoint."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, Field

from strangelang_translator.models.lexicon import Lexeme, UniversalPOS
from strangelang_translator.models.morphosyntax import MorphParadigm, SyntaxProfile
from strangelang_translator.models.overrides import SemanticOverride
from strangelang_translator.models.phonology import PhonologyConfig


class LanguageMetadata(BaseModel):
    """Identifying metadata for a compiled language node or checkpoint."""

    node_id: str
    name: str
    description: str = ""
    parent_id: str | None = None
    checkpoint: int = 0
    source_language: str | None = None


class LanguageState(BaseModel):
    """Complete diachronic state of a language at one point in evolutionary history."""

    metadata: LanguageMetadata
    phonology: PhonologyConfig = Field(default_factory=PhonologyConfig)
    lexicon: dict[str, Lexeme] = Field(default_factory=dict)
    paradigms: dict[str, MorphParadigm] = Field(default_factory=dict)
    syntax: SyntaxProfile = Field(default_factory=SyntaxProfile)
    overrides: dict[str, SemanticOverride] = Field(default_factory=dict)
    syncretism_notes: list[str] = Field(default_factory=list)

    def clone(self) -> LanguageState:
        """Return an independent deep copy of this LanguageState."""
        return self.model_copy(deep=True)

    def fingerprint(self) -> str:
        """Return deterministic SHA-256 hash over canonical serialised state."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_paradigm(self, pos: UniversalPOS, inflection_class: str = "default") -> MorphParadigm | None:
        """Find best matching paradigm for (pos, inflection_class)."""
        exact: MorphParadigm | None = None
        fallback: MorphParadigm | None = None
        for p in self.paradigms.values():
            if p.pos == pos:
                if p.inflection_class == inflection_class:
                    exact = p
                    break
                if p.inflection_class == "default" and fallback is None:
                    fallback = p
        if exact or fallback:
            return exact or fallback
        if pos == "PROPN":
            return self.get_paradigm("NOUN", inflection_class)
        return None

    def find_proper_noun_lexemes(self, literal: str) -> list[Lexeme]:
        """Resolve registered PROPN lexemes matching *literal* (single- or multi-word, case-insensitive)."""
        direct = self.find_lexemes_by_concept(f"{literal}|PROPN", pos="PROPN")
        if direct:
            return direct
        norm = " ".join(literal.replace("_", " ").split()).lower()
        if not norm:
            return []
        matches: list[Lexeme] = []
        seen_ids: set[str] = set()
        for cid, ov in self.overrides.items():
            if ov.kind in {"concept_remap", "coinage"} and ov.target_lexeme_id and cid.endswith("|PROPN"):
                ov_norm = " ".join(cid.split("|", 1)[0].replace("_", " ").split()).lower()
                if ov_norm == norm:
                    target = self.lexicon.get(ov.target_lexeme_id)
                    if target is not None and target.pos == "PROPN" and target.lexeme_id not in seen_ids:
                        matches.append(target)
                        seen_ids.add(target.lexeme_id)
        for lex in self.lexicon.values():
            if lex.pos != "PROPN" or lex.lexeme_id in seen_ids:
                continue
            for cid in lex.concepts:
                if cid.endswith("|PROPN"):
                    c_norm = " ".join(cid.split("|", 1)[0].replace("_", " ").split()).lower()
                    if c_norm == norm:
                        matches.append(lex)
                        seen_ids.add(lex.lexeme_id)
                        break
        matches.sort(key=lambda l: l.frequency, reverse=True)
        return matches

    def find_lexemes_by_concept(
        self, concept_id: str, pos: UniversalPOS | None = None
    ) -> list[Lexeme]:
        """Resolve lexemes for a concept, honouring explicit overrides first."""
        ov = self.overrides.get(concept_id)
        if ov and ov.kind in {"concept_remap", "coinage"} and ov.target_lexeme_id:
            target = self.lexicon.get(ov.target_lexeme_id)
            if target is not None and (pos is None or target.pos == pos):
                return [target]

        matches: list[Lexeme] = []
        for lex in self.lexicon.values():
            if pos is not None and lex.pos != pos:
                continue
            if concept_id in lex.concepts:
                matches.append(lex)
        if matches:
            matches.sort(key=lambda l: l.frequency, reverse=True)
            return matches

        cid_low = concept_id.lower()
        for ov_cid, ov_entry in self.overrides.items():
            if (
                ov_cid.lower() == cid_low
                and ov_entry.kind in {"concept_remap", "coinage"}
                and ov_entry.target_lexeme_id
            ):
                target = self.lexicon.get(ov_entry.target_lexeme_id)
                if target is not None and (pos is None or target.pos == pos):
                    return [target]

        for lex in self.lexicon.values():
            if pos is not None and lex.pos != pos:
                continue
            if any(c.lower() == cid_low for c in lex.concepts):
                matches.append(lex)
        matches.sort(key=lambda l: l.frequency, reverse=True)
        return matches

    def find_lexeme_by_id_or_concept(
        self, identifier: str, pos: UniversalPOS | None = None
    ) -> Lexeme | None:
        if identifier in self.lexicon:
            return self.lexicon[identifier]
        matches = self.find_lexemes_by_concept(identifier, pos=pos)
        return matches[0] if matches else None
