"""Declarative synchronic morphophonology: stem mutation rules and reversible inversion (N2-10)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.segment import parse_segment

if TYPE_CHECKING:
    from strangelang_translate.models.phonology import FeatureEngine

StemMutationKind = Literal["initial_mutation", "umlaut", "ablaut", "gradation"]
StemMutationPosition = Literal[
    "auto", "initial", "stressed_vowel", "first_vowel", "last_vowel", "medial_onset"
]


class StemMutationRule(BaseModel):
    """Declarative stem-internal mutation triggered by morphological feature bundles."""

    rule_id: str
    kind: StemMutationKind
    features: dict[str, str] = Field(default_factory=dict)
    conditioning_env: str | None = None
    mapping: dict[str, str] = Field(default_factory=dict)
    target_position: StemMutationPosition = "auto"
    gloss_label: str | None = None

    def matches(self, target_features: dict[str, str]) -> bool:
        """Return True if all required features match *target_features*."""
        for k, v in self.features.items():
            if target_features.get(k) != v:
                return False
        return True

    def format_gloss(self) -> str:
        if self.gloss_label:
            return self.gloss_label
        if not self.features:
            return self.kind.upper()
        return ".".join(self.features[k].upper() for k in sorted(self.features.keys()))

    def resolved_position(self) -> Literal["initial", "stressed_vowel", "first_vowel", "last_vowel", "medial_onset"]:
        if self.target_position != "auto":
            return self.target_position
        if self.kind == "initial_mutation":
            return "initial"
        if self.kind == "gradation":
            return "medial_onset"
        return "stressed_vowel"


STEM_MUTATION_PRESETS: dict[str, dict[str, Any]] = {
    "celtic_lenition": {
        "kind": "initial_mutation",
        "target_position": "initial",
        "mapping": {
            "p": "f",
            "t": "θ",
            "k": "x",
            "b": "v",
            "d": "ð",
            "ɡ": "ɣ",
            "g": "ɣ",
            "m": "v",
        },
        "gloss_label": "LEN",
    },
    "germanic_umlaut": {
        "kind": "umlaut",
        "target_position": "stressed_vowel",
        "mapping": {
            "a": "ɛ",
            "o": "ø",
            "u": "y",
            "ɑ": "ɛ",
            "ɔ": "œ",
            "ʊ": "ʏ",
        },
        "gloss_label": "UML",
    },
    "ie_ablaut": {
        "kind": "ablaut",
        "target_position": "stressed_vowel",
        "mapping": {
            "i": "a",
            "e": "o",
            "ɪ": "æ",
            "ɛ": "ɔ",
        },
        "gloss_label": "ABL",
    },
    "finnic_gradation": {
        "kind": "gradation",
        "target_position": "medial_onset",
        "mapping": {
            "pː": "p",
            "tː": "t",
            "kː": "k",
            "p": "v",
            "t": "d",
            "k": "",
        },
        "gloss_label": "WEAK",
    },
}


def build_preset_stem_mutation(
    preset_id: str,
    features: dict[str, str],
    *,
    rule_id: str | None = None,
    gloss_label: str | None = None,
) -> StemMutationRule:
    """Construct a :class:`StemMutationRule` from a named canonical preset."""
    if preset_id not in STEM_MUTATION_PRESETS:
        raise ValueError(f"Unknown stem mutation preset '{preset_id}'.")
    spec = STEM_MUTATION_PRESETS[preset_id]
    return StemMutationRule(
        rule_id=rule_id or f"sm_{preset_id}",
        kind=spec["kind"],
        features=dict(features),
        mapping=dict(spec["mapping"]),
        target_position=spec["target_position"],
        gloss_label=gloss_label or spec.get("gloss_label"),
    )


def _locate_target_indices(
    stem_ipa: list[str],
    position: str,
    engine: FeatureEngine,
) -> list[int]:
    if not stem_ipa:
        return []
    if position == "initial":
        return [0]
    v_idxs = [i for i, p in enumerate(stem_ipa) if engine.matches(p, {"syl": True})]
    if position == "first_vowel":
        return [v_idxs[0]] if v_idxs else []
    if position == "last_vowel":
        return [v_idxs[-1]] if v_idxs else []
    if position == "stressed_vowel":
        if not v_idxs:
            return []
        stressed = [i for i in v_idxs if stem_ipa[i].startswith("\u02c8")]
        return [stressed[0]] if stressed else [v_idxs[0]]
    # medial_onset: prefer non-syllabic segment strictly between two vowels
    if len(v_idxs) >= 2:
        first_v = v_idxs[0]
        last_v = v_idxs[-1]
        for i in range(first_v + 1, last_v):
            if not engine.matches(stem_ipa[i], {"syl": True}):
                return [i]
    for i in range(1, len(stem_ipa) - 1):
        if not engine.matches(stem_ipa[i], {"syl": True}):
            return [i]
    return []


def _norm_key(seg: str) -> str:
    return parse_segment(seg).canonical_str(include_prosody=True) if seg else ""


def _split_stress(seg: str) -> tuple[str, str]:
    if seg.startswith("\u02c8"):
        return "\u02c8", seg[1:]
    if seg.startswith("\u02cc"):
        return "\u02cc", seg[1:]
    return "", seg


def apply_stem_mutation(
    stem_ipa: list[str],
    rule: StemMutationRule,
    engine: FeatureEngine | None = None,
) -> tuple[list[str], bool]:
    """Apply a single :class:`StemMutationRule` to *stem_ipa*, returning ``(phones, changed)``."""
    if not stem_ipa or not rule.mapping:
        return list(stem_ipa), False
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()
    pos = rule.resolved_position()
    idxs = _locate_target_indices(stem_ipa, pos, eng)
    if not idxs:
        return list(stem_ipa), False

    norm_map: dict[str, str] = {}
    for k, v in rule.mapping.items():
        nk = _norm_key(k)
        nv = _norm_key(v) if v else ""
        if nk:
            norm_map[nk] = nv
        # Accept plain 'g' / IPA 'ɡ' interchangeably in lookups
        if k == "g":
            norm_map["ɡ"] = nv
        elif k == "ɡ":
            norm_map["g"] = nv

    out = list(stem_ipa)
    changed = False
    for idx in idxs:
        orig = out[idx]
        stress_pref, body = _split_stress(orig)
        key_match = None
        if orig in norm_map:
            key_match = orig
        elif body in norm_map:
            key_match = body
        else:
            stripped = eng.strip_prosody(orig)
            if stripped in norm_map:
                key_match = stripped
        if key_match is None:
            continue
        repl = norm_map[key_match]
        if repl == "":
            out.pop(idx)
            changed = True
        else:
            new_seg = f"{stress_pref}{repl}" if key_match != orig else repl
            if new_seg != orig:
                out[idx] = new_seg
                changed = True
    return out, changed


def invert_stem_mutation_candidates(
    surface_ipa: list[str],
    rule: StemMutationRule,
    engine: FeatureEngine | None = None,
) -> list[list[str]]:
    """Generate candidate pre-mutation base stems for *surface_ipa* under *rule*."""
    if not surface_ipa or not rule.mapping:
        return []
    eng = engine
    if eng is None:
        from strangelang_translate.models.phonology import get_feature_engine

        eng = get_feature_engine()

    # Build inverse mapping: surface_seg -> list[source_seg]
    inv_map: dict[str, list[str]] = {}
    deleted_sources: list[str] = []
    for src, tgt in rule.mapping.items():
        ns = _norm_key(src)
        nt = _norm_key(tgt) if tgt else ""
        if not ns:
            continue
        if nt == "":
            if ns not in deleted_sources:
                deleted_sources.append(ns)
        else:
            inv_map.setdefault(nt, [])
            if ns not in inv_map[nt]:
                inv_map[nt].append(ns)

    results: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(cand: list[str]) -> None:
        t = tuple(cand)
        if cand and t not in seen:
            seen.add(t)
            results.append(cand)

    pos = rule.resolved_position()
    for idx in _locate_target_indices(surface_ipa, pos, eng):
        cur = surface_ipa[idx]
        stress_pref, body = _split_stress(cur)
        for lookup_k in (cur, body, eng.strip_prosody(cur)):
            for src_seg in inv_map.get(lookup_k, ()):
                cand = list(surface_ipa)
                cand[idx] = f"{stress_pref}{src_seg}" if lookup_k != cur else src_seg
                _add(cand)

    # Deletion inversion (e.g. Finnic k -> ∅ between vowels)
    if deleted_sources and pos == "medial_onset":
        v_idxs = [i for i, p in enumerate(surface_ipa) if eng.matches(p, {"syl": True})]
        for vi in range(len(v_idxs) - 1):
            a_i, b_i = v_idxs[vi], v_idxs[vi + 1]
            if b_i == a_i + 1:
                for src_seg in deleted_sources:
                    cand = surface_ipa[:b_i] + [src_seg] + surface_ipa[b_i:]
                    _add(cand)

    return results
