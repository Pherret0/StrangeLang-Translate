"""Read-only orthography resolution and surface rendering."""

from strangelang_translator.orthography.adaptive import (
    PhonemeMappingEntry,
    ResolvedOrthography,
    detect_rule_collisions,
    render_unlisted_phone,
    resolve_orthography,
)
from strangelang_translator.orthography.surface import render_lexeme_surface

__all__ = [
    "PhonemeMappingEntry",
    "ResolvedOrthography",
    "detect_rule_collisions",
    "render_lexeme_surface",
    "render_unlisted_phone",
    "resolve_orthography",
]
