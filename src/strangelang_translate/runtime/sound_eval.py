"""Minimal read-only declarative sound-rule parser and phonological evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from strangelang_translate.models.phonology import (
    TONE_TO_FEATURE,
    FeatureEngine,
    IPASegmenter,
    PhonotacticsProfile,
    ToneSandhiRule,
    get_feature_engine,
)
from strangelang_translate.models.segment import parse_segment

POSITIONAL_SYLLABLE_FEATURES: frozenset[str] = frozenset(
    {"onset", "coda", "nucleus", "open", "closed"}
)

_TONE_SHORTHAND_MAP: dict[str, str] = {
    "H": "high_tone",
    "HM": "high_mid_tone",
    "M": "mid_tone",
    "LM": "low_mid_tone",
    "L": "low_tone",
    "LH": "rising_tone",
    "HL": "falling_tone",
    "LHL": "peaking_tone",
    "HLH": "dipping_tone",
}

_ALPHA_GREEK_TO_NAME: dict[str, str] = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
}
_ALPHA_TOKEN_RE = re.compile(r"^([+-]?)(α|β|γ|δ)(.+)$")
_ALPHA_ASCII_RE = re.compile(r"^([+-]?)(alpha|beta|gamma|delta):(.+)$", re.IGNORECASE)
_CAPTURE_TARGET_RE = re.compile(r"^\$(\d)(?:[:=](.+))?$")
_CAPTURE_RHS_RE = re.compile(r"^\$(\d)(?:\[([^\]]+)\])?$")


def _normalise_rule_feature_key(raw_key: str) -> str:
    stripped = raw_key.strip()
    if stripped in _TONE_SHORTHAND_MAP:
        return _TONE_SHORTHAND_MAP[stripped]
    return stripped


class SoundRuleSyntaxError(ValueError):
    """Raised when a declarative sound rule string has invalid syntax or disallowed directives."""


@dataclass(frozen=True)
class PatternElement:
    """Single element in a phonological target or environment pattern."""

    kind: Literal[
        "boundary",
        "morpheme_boundary",
        "syllable_boundary",
        "literal",
        "set",
        "features",
        "zero",
        "wildcard",
        "backref",
    ]
    literal: str = ""
    choices: tuple[str, ...] = ()
    features: dict[str, bool] = field(default_factory=dict)
    alpha_features: dict[str, tuple[str, bool]] = field(default_factory=dict)
    capture_index: int | None = None
    repeat_star: bool = False


@dataclass(frozen=True)
class ReplacementItem:
    """Single output segment or capture reference inside a template replacement."""

    kind: Literal["literal", "capture"]
    literal: str = ""
    capture_index: int | None = None
    features: dict[str, bool] = field(default_factory=dict)
    alpha_features: dict[str, tuple[str, bool]] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplacementSpec:
    """Right-hand side of a sound change rule."""

    kind: Literal["zero", "literals", "features", "template"]
    literals: tuple[str, ...] = ()
    features: dict[str, bool] = field(default_factory=dict)
    alpha_features: dict[str, tuple[str, bool]] = field(default_factory=dict)
    template_items: tuple[ReplacementItem, ...] = ()


@dataclass(frozen=True)
class SoundRuleAST:
    target: tuple[PatternElement, ...]
    replacement: ReplacementSpec
    left_env: tuple[PatternElement, ...] = ()
    right_env: tuple[PatternElement, ...] = ()
    exceptions: tuple[tuple[tuple[PatternElement, ...], tuple[PatternElement, ...]], ...] = ()
    raw: str = ""


@dataclass(frozen=True)
class SyllableAnalysis:
    """Computed syllable boundaries, segment-position sets, and moraic weights for a phone sequence."""

    boundaries: frozenset[int] = field(default_factory=frozenset)
    onset_indices: frozenset[int] = field(default_factory=frozenset)
    nucleus_indices: frozenset[int] = field(default_factory=frozenset)
    coda_indices: frozenset[int] = field(default_factory=frozenset)
    open_syllable_indices: frozenset[int] = field(default_factory=frozenset)
    closed_syllable_indices: frozenset[int] = field(default_factory=frozenset)
    syllable_weights: tuple[int, ...] = ()


_EMPTY_SYLLABLE_ANALYSIS = SyllableAnalysis()

_HARMONIC_STOP_ORDER: dict[str, int] = {
    "p": 0, "b": 0, "p͡f": 0, "b͡v": 0,
    "t": 1, "d": 1, "t͡s": 1, "d͡z": 1, "t͡ʃ": 1, "d͡ʒ": 1,
    "c": 2, "ɟ": 2, "t͡ɕ": 2, "d͡ʑ": 2,
    "k": 3, "ɡ": 3, "g": 3, "q": 4, "ɢ": 4,
}


def _sonority_rank(phone: str, engine: FeatureEngine) -> int:
    """Clements 5-level Sonority Sequencing Principle rank (0=obstruent .. 4=vowel)."""
    feats = engine.get_features(phone)
    if feats.get("syl"):
        return 4
    if not feats.get("son"):
        return 0
    if feats.get("nas"):
        return 1
    if feats.get("lat") or feats.get("rhotic") or feats.get("trill") or feats.get("tap"):
        return 2
    return 3


def _valid_sonority_onset(
    run: list[str],
    engine: FeatureEngine,
    *,
    allow_s_clusters: bool = False,
    allow_harmonic_clusters: bool = False,
) -> bool:
    if len(run) <= 1:
        return True
    ranks = [_sonority_rank(p, engine) for p in run]
    if all(ranks[i] < ranks[i + 1] for i in range(len(ranks) - 1)):
        return True
    # SSP-violating s-clusters (sibilant fricative + voiceless stop + rising sonority tail, e.g. sp, str, ʃpl)
    if allow_s_clusters and len(run) >= 2 and engine.matches(run[0], {"strid": True, "fricative": True}):
        rest_ok = len(run) == 2 or all(ranks[i] < ranks[i + 1] for i in range(1, len(ranks) - 1))
        if rest_ok and engine.matches(run[1], {"stop": True, "voi": False}):
            return True
    # Georgian-style front-to-back harmonic stop/affricate clusters (e.g. pt, tk, bd, t͡sk)
    if allow_harmonic_clusters:
        stop_ranks: list[int] = []
        for p in run:
            base, _, _ = engine.split_phone(p)
            sr = _HARMONIC_STOP_ORDER.get(base)
            if sr is None:
                stop_ranks = []
                break
            stop_ranks.append(sr)
        if len(stop_ranks) == len(run) and all(stop_ranks[i] < stop_ranks[i + 1] for i in range(len(stop_ranks) - 1)):
            return True
    return False


def _declared_diphthong_pairs(
    diphthongs: list[str] | tuple[str, ...] | set[str] | None,
) -> set[tuple[str, str]]:
    """Extract canonical ``(v1_base, v2_base)`` pairs from declared monophonemic diphthongs."""
    if not diphthongs:
        return set()
    pairs: set[tuple[str, str]] = set()
    for dp in diphthongs:
        seg = parse_segment(dp)
        if seg.offglide and seg.parts:
            pairs.add((seg.parts[0], seg.offglide[0]))
        elif len(seg.parts) >= 2:
            pairs.add((seg.parts[0], seg.parts[1]))
    return pairs


def syllabify_phones(
    phones: list[str],
    engine: FeatureEngine,
    phonotactics: PhonotacticsProfile | None = None,
    coda_weight: Literal["heavy", "light"] = "heavy",
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> SyllableAnalysis:
    """Syllabify *phones* using Sonority-Guided Maximal Onset respecting *phonotactics*."""
    vowel_idxs = [i for i, p in enumerate(phones) if engine.matches(p, {"syl": True})]
    if not vowel_idxs:
        if phonotactics is not None and phonotactics.allow_obstruent_nuclei and phones:
            # Nuxalk/Berber-style vowelless/obstruent-nucleus syllables: pick local sonority peaks
            son_scores = [_sonority_rank(p, engine) for p in phones]
            peaks: list[int] = []
            for idx, sc in enumerate(son_scores):
                left_ok = idx == 0 or sc >= son_scores[idx - 1]
                right_ok = idx == len(son_scores) - 1 or sc > son_scores[idx + 1]
                if left_ok and right_ok and (not peaks or idx > peaks[-1] + 1):
                    peaks.append(idx)
            vowel_idxs = peaks or [len(phones) - 1]
        else:
            return _EMPTY_SYLLABLE_ANALYSIS

    # Identify adjacent non-syllabic vowel offglides (e.g. ['p', 'a', 'ɪ̯', 'k']) AND
    # declared unmarked monophonemic diphthongs (e.g. ['p', 'a', 'ɪ', 'k'] with diphthongs=['aɪ']).
    offglide_of: dict[int, int] = {}
    diph_pairs = _declared_diphthong_pairs(diphthongs)
    if diph_pairs:
        filtered_v: list[int] = []
        skip_next = False
        for pos_k, v_idx in enumerate(vowel_idxs):
            if skip_next:
                skip_next = False
                continue
            filtered_v.append(v_idx)
            if pos_k + 1 < len(vowel_idxs) and vowel_idxs[pos_k + 1] == v_idx + 1:
                s1 = parse_segment(phones[v_idx])
                s2 = parse_segment(phones[v_idx + 1])
                if s1.parts and s2.parts and (s1.parts[0], s2.parts[0]) in diph_pairs:
                    offglide_of[v_idx + 1] = v_idx
                    skip_next = True
        vowel_idxs = filtered_v
    for v_idx in vowel_idxs:
        nxt = v_idx + 1
        if nxt < len(phones) and nxt not in offglide_of:
            n_seg = parse_segment(phones[nxt])
            if "non_syllabic" in n_seg.modifiers:
                offglide_of[nxt] = v_idx
        prv = v_idx - 1
        if prv >= 0 and prv not in offglide_of:
            p_seg = parse_segment(phones[prv])
            if "non_syllabic" in p_seg.modifiers and prv not in vowel_idxs:
                offglide_of[prv] = v_idx

    internal_boundaries: list[int] = []
    has_pt = phonotactics is not None and phonotactics.has_constraints()
    allow_s = bool(phonotactics and phonotactics.allow_s_clusters)
    allow_harm = bool(phonotactics and phonotactics.allow_harmonic_clusters)
    for k in range(len(vowel_idxs) - 1):
        c_start = vowel_idxs[k] + 1
        c_end = vowel_idxs[k + 1]
        # Advance c_start past any trailing offglide attached to vowel k
        while c_start < c_end and offglide_of.get(c_start) == vowel_idxs[k]:
            c_start += 1
        # Pull c_end back before any leading onglide attached to vowel k+1
        while c_end > c_start and offglide_of.get(c_end - 1) == vowel_idxs[k + 1]:
            c_end -= 1
        run = phones[c_start:c_end]
        if not run:
            internal_boundaries.append(c_start)
            continue

        chosen_s: int | None = None
        if has_pt:
            assert phonotactics is not None
            require_ssp = not bool(phonotactics.allowed_onset_clusters)
            # Pass 1: phonotactics + rising sonority (unless explicit onset clusters override SSP)
            for s in range(len(run) + 1):
                coda_part = run[:s]
                onset_part = run[s:]
                if (
                    phonotactics._coda_ok(coda_part, engine)
                    and phonotactics._onset_ok(onset_part, engine)
                    and (
                        not require_ssp
                        or _valid_sonority_onset(
                            onset_part,
                            engine,
                            allow_s_clusters=allow_s,
                            allow_harmonic_clusters=allow_harm,
                        )
                    )
                ):
                    chosen_s = s
                    break
            # Pass 2: phonotactics alone
            if chosen_s is None:
                for s in range(len(run) + 1):
                    if phonotactics._coda_ok(run[:s], engine) and phonotactics._onset_ok(
                        run[s:], engine
                    ):
                        chosen_s = s
                        break
        # Fallback / unconstrained: smallest s with rising-sonority onset
        if chosen_s is None:
            for s in range(len(run) + 1):
                if _valid_sonority_onset(
                    run[s:],
                    engine,
                    allow_s_clusters=allow_s,
                    allow_harmonic_clusters=allow_harm,
                ):
                    chosen_s = s
                    break
        if chosen_s is None:
            chosen_s = len(run)
        internal_boundaries.append(c_start + chosen_s)

    onsets: set[int] = set()
    nuclei: set[int] = set(vowel_idxs) | set(offglide_of.keys())
    codas: set[int] = set()
    open_idxs: set[int] = set()
    closed_idxs: set[int] = set()

    bounds_edges = [0, *internal_boundaries, len(phones)]
    weights: list[int] = []
    for k, v_idx in enumerate(vowel_idxs):
        start = bounds_edges[k]
        end = bounds_edges[k + 1]
        for idx in range(start, end):
            if idx in nuclei:
                continue
            if idx < v_idx:
                onsets.add(idx)
            else:
                codas.add(idx)
        has_coda = any(idx not in nuclei and idx > v_idx for idx in range(start, end))
        target_set = closed_idxs if has_coda else open_idxs
        for idx in range(start, end):
            target_set.add(idx)
        # Moraic weight: long vowel or diphthong = 2, short vowel/syllabic C = 1, +1 if closed & coda_weight=="heavy"
        nuc_seg = parse_segment(phones[v_idx])
        has_offglide = any(offglide_of.get(idx) == v_idx for idx in range(start, end))
        mora = 2 if (nuc_seg.length in {"long", "overlong"} or nuc_seg.is_diphthong or has_offglide) else 1
        if has_coda and coda_weight == "heavy":
            mora += 1
        # Onset-sensitive weight (Pirahã / Aranda — E3-1)
        if phonotactics is not None and phonotactics.onset_weight != "none":
            onset_segs = [phones[idx] for idx in range(start, v_idx) if idx not in nuclei]
            ow = phonotactics.onset_weight
            if ow == "voiceless_heavy" and any(not engine.matches(p, {"voi": True}) for p in onset_segs):
                mora += 1
            elif ow == "voiced_heavy" and any(engine.matches(p, {"voi": True}) for p in onset_segs):
                mora += 1
            elif ow == "cluster_heavy" and len(onset_segs) >= 2:
                mora += 1
        weights.append(mora)

    return SyllableAnalysis(
        boundaries=frozenset(internal_boundaries),
        onset_indices=frozenset(onsets),
        nucleus_indices=frozenset(nuclei),
        coda_indices=frozenset(codas),
        open_syllable_indices=frozenset(open_idxs),
        closed_syllable_indices=frozenset(closed_idxs),
        syllable_weights=tuple(weights),
    )


def rule_uses_syllable_info(rule: SoundRuleAST, engine: FeatureEngine) -> bool:
    """Return True if *rule* references `.`/`$` boundaries or syllable-position features."""
    seqs: list[tuple[PatternElement, ...]] = [rule.target, rule.left_env, rule.right_env]
    for exc_l, exc_r in rule.exceptions:
        seqs.append(exc_l)
        seqs.append(exc_r)
    for seq in seqs:
        for elem in seq:
            if elem.kind == "syllable_boundary":
                return True
            if elem.kind == "features" and any(
                engine.normalise_feature_name(k) in POSITIONAL_SYLLABLE_FEATURES
                for k in elem.features
            ):
                return True
    return False


def _parse_feature_spec_list(
    parts: list[str],
) -> tuple[dict[str, bool], dict[str, tuple[str, bool]]] | None:
    """Parse ``[+feat, -feat, αfeat, -αfeat, alpha:feat]`` parts; return None if not feature specs."""
    feats: dict[str, bool] = {}
    alphas: dict[str, tuple[str, bool]] = {}
    for raw_p in parts:
        p = raw_p.strip()
        if not p:
            continue
        m_a = _ALPHA_ASCII_RE.match(p)
        if m_a:
            sign, vname, fkey = m_a.groups()
            alphas[_normalise_rule_feature_key(fkey)] = (vname.lower(), sign != "-")
            continue
        m_g = _ALPHA_TOKEN_RE.match(p)
        if m_g:
            sign, gch, fkey = m_g.groups()
            alphas[_normalise_rule_feature_key(fkey)] = (_ALPHA_GREEK_TO_NAME[gch], sign != "-")
            continue
        if p[0] in {"+", "-"} and len(p) > 1:
            feats[_normalise_rule_feature_key(p[1:])] = p[0] == "+"
            continue
        return None
    if not feats and not alphas:
        return None
    return feats, alphas


def _split_top_level_tokens(expr: str) -> list[str]:
    tokens: list[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        # Merge V[...] / C[...] / $N:[...] / $N[...] shorthand into a single token (B1-8, E2-3)
        if ch == "$" and i + 1 < n and expr[i + 1].isdigit():
            j = i + 2
            if j < n and expr[j] in {":", "="}:
                j += 1
            if j < n and expr[j] == "[":
                end = expr.find("]", j + 1)
                if end == -1:
                    raise SoundRuleSyntaxError(f"Unclosed '[' in pattern: {expr}")
                j = end + 1
            else:
                while j < n and not expr[j].isspace() and expr[j] not in {"[", "*"}:
                    j += 1
            tok = expr[i:j]
            i = j
            if i < n and expr[i] == "*":
                tok += "*"
                i += 1
            tokens.append(tok)
        elif ch in {"V", "C"} and i + 1 < n and expr[i + 1] == "[":
            end = expr.find("]", i + 1)
            if end == -1:
                raise SoundRuleSyntaxError(f"Unclosed '[' in pattern: {expr}")
            tok = expr[i : end + 1]
            i = end + 1
            if i < n and expr[i] == "*":
                tok += "*"
                i += 1
            tokens.append(tok)
        elif ch == "[":
            end = expr.find("]", i)
            if end == -1:
                raise SoundRuleSyntaxError(f"Unclosed '[' in pattern: {expr}")
            tok = expr[i : end + 1]
            i = end + 1
            if i < n and expr[i] == "*":
                tok += "*"
                i += 1
            tokens.append(tok)
        else:
            j = i
            while j < n and not expr[j].isspace() and expr[j] != "[":
                if expr[j] in {"V", "C"} and j + 1 < n and expr[j + 1] == "[" and j > i:
                    break
                j += 1
            tokens.append(expr[i:j])
            i = j
    return tokens


def _parse_pattern_element(tok: str, seen_captures: set[int] | None = None) -> PatternElement:
    repeat_star = False
    if tok.endswith("*") and len(tok) > 1:
        repeat_star = True
        tok = tok[:-1]

    m_cap = _CAPTURE_TARGET_RE.match(tok)
    if m_cap:
        cap_idx = int(m_cap.group(1))
        qual = m_cap.group(2)
        if qual is None:
            if seen_captures is not None and cap_idx in seen_captures:
                return PatternElement(kind="backref", capture_index=cap_idx, repeat_star=repeat_star)
            if seen_captures is not None:
                seen_captures.add(cap_idx)
            return PatternElement(kind="wildcard", capture_index=cap_idx, repeat_star=repeat_star)
        if seen_captures is not None:
            seen_captures.add(cap_idx)
        inner_el = _parse_pattern_element(qual, seen_captures=None)
        return PatternElement(
            kind=inner_el.kind,
            literal=inner_el.literal,
            choices=inner_el.choices,
            features=inner_el.features,
            alpha_features=inner_el.alpha_features,
            capture_index=cap_idx,
            repeat_star=repeat_star,
        )

    if tok == "#":
        return PatternElement(kind="boundary")
    if tok == "+":
        return PatternElement(kind="morpheme_boundary")
    if tok in {".", "$"}:
        return PatternElement(kind="syllable_boundary")
    if tok == "0":
        return PatternElement(kind="zero")
    if tok == "V":
        return PatternElement(kind="features", features={"syl": True}, repeat_star=repeat_star)
    if tok == "C":
        return PatternElement(kind="features", features={"syl": False}, repeat_star=repeat_star)
    if len(tok) >= 3 and tok[0] in {"V", "C"} and tok[1] == "[" and tok.endswith("]"):
        inner = tok[2:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        parsed_fs = _parse_feature_spec_list(parts)
        if parsed_fs is None:
            raise SoundRuleSyntaxError(f"Expected [+feat]/[-feat]/[αfeat] inside {tok}")
        feats = {"syl": tok[0] == "V", **parsed_fs[0]}
        return PatternElement(
            kind="features",
            features=feats,
            alpha_features=parsed_fs[1],
            repeat_star=repeat_star,
        )
    if tok.startswith("[") and tok.endswith("]"):
        inner = tok[1:-1].strip()
        if "," in inner:
            parts = [p.strip() for p in inner.split(",") if p.strip()]
        else:
            parts = [p.strip() for p in inner.split() if p.strip()]
        parsed_fs = _parse_feature_spec_list(parts)
        if parsed_fs is not None:
            return PatternElement(
                kind="features",
                features=parsed_fs[0],
                alpha_features=parsed_fs[1],
                repeat_star=repeat_star,
            )
        # Comma-less set shorthand e.g. [ptk] -> ('p', 't', 'k') (B1-8)
        if "," not in inner and len(parts) == 1:
            segs = IPASegmenter.segment(parts[0])
            if len(segs) > 1:
                return PatternElement(kind="set", choices=tuple(segs), repeat_star=repeat_star)
        return PatternElement(kind="set", choices=tuple(parts), repeat_star=repeat_star)
    return PatternElement(kind="literal", literal=tok, repeat_star=repeat_star)


def _parse_unbracketed_token(tok: str) -> list[PatternElement]:
    if tok == "0":
        return [PatternElement(kind="zero")]
    elems: list[PatternElement] = []
    i = 0
    n = len(tok)
    while i < n:
        ch = tok[i]
        if ch == "#":
            elems.append(PatternElement(kind="boundary"))
            i += 1
        elif ch == "+":
            elems.append(PatternElement(kind="morpheme_boundary"))
            i += 1
        elif ch in {".", "$"}:
            elems.append(PatternElement(kind="syllable_boundary"))
            i += 1
        elif ch in {"V", "C"}:
            repeat_star = False
            i += 1
            if i < n and tok[i] == "*":
                repeat_star = True
                i += 1
            elems.append(
                PatternElement(
                    kind="features",
                    features={"syl": ch == "V"},
                    repeat_star=repeat_star,
                )
            )
        else:
            j = i
            while j < n and tok[j] not in {"#", "+", ".", "$", "V", "C", "*"}:
                j += 1
            chunk = tok[i:j]
            i = j
            repeat_star = False
            if i < n and tok[i] == "*":
                repeat_star = True
                i += 1
            if not chunk:
                continue
            segs = IPASegmenter.segment(chunk) or [chunk]
            for seg_idx, seg in enumerate(segs):
                elems.append(
                    PatternElement(
                        kind="literal",
                        literal=seg,
                        repeat_star=(repeat_star and seg_idx == len(segs) - 1),
                    )
                )
    return elems


def _parse_pattern_sequence(
    expr: str, seen_captures: set[int] | None = None
) -> tuple[PatternElement, ...]:
    expr = expr.strip()
    if not expr:
        return ()
    out: list[PatternElement] = []
    for tok in _split_top_level_tokens(expr):
        if (
            tok.startswith("[")
            or tok.startswith("$")
            or (len(tok) >= 3 and tok[0] in {"V", "C"} and tok[1] == "[")
        ):
            out.append(_parse_pattern_element(tok, seen_captures=seen_captures))
        else:
            out.extend(_parse_unbracketed_token(tok))
    return tuple(out)


def _parse_replacement(expr: str) -> ReplacementSpec:
    expr = expr.strip()
    if expr == "0":
        return ReplacementSpec(kind="zero")
    if expr.startswith("[") and expr.endswith("]"):
        inner = expr[1:-1].strip()
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        parsed_fs = _parse_feature_spec_list(parts)
        if parsed_fs is not None:
            return ReplacementSpec(
                kind="features",
                features=parsed_fs[0],
                alpha_features=parsed_fs[1],
            )
    tokens = _split_top_level_tokens(expr)
    if any(t.startswith("$") for t in tokens):
        t_items: list[ReplacementItem] = []
        for t in tokens:
            m_rhs = _CAPTURE_RHS_RE.match(t)
            if m_rhs:
                c_idx = int(m_rhs.group(1))
                f_raw = m_rhs.group(2)
                c_feats: dict[str, bool] = {}
                c_alphas: dict[str, tuple[str, bool]] = {}
                if f_raw:
                    f_parts = [p.strip() for p in f_raw.split(",") if p.strip()]
                    parsed_fs = _parse_feature_spec_list(f_parts)
                    if parsed_fs is None:
                        raise SoundRuleSyntaxError(
                            f"Invalid feature delta inside capture replacement '{t}': {expr}"
                        )
                    c_feats, c_alphas = parsed_fs
                t_items.append(
                    ReplacementItem(
                        kind="capture",
                        capture_index=c_idx,
                        features=c_feats,
                        alpha_features=c_alphas,
                    )
                )
            elif t.startswith("["):
                raise SoundRuleSyntaxError(
                    f"Attach feature brackets directly to a capture (e.g. $1[+long]) on the RHS of '->': {expr}"
                )
            else:
                for seg in IPASegmenter.segment(t) or [t]:
                    t_items.append(ReplacementItem(kind="literal", literal=seg))
        return ReplacementSpec(kind="template", template_items=tuple(t_items))
    # Catch SPE trap e.g. 'sound a -> e [+long]' (B1-8)
    for t in tokens:
        if t.startswith("["):
            raise SoundRuleSyntaxError(
                f"Cannot mix literal segments and feature brackets on the right-hand side of '->': {expr}"
            )
    literals: list[str] = []
    for t in tokens:
        literals.extend(IPASegmenter.segment(t) or [t])
    return ReplacementSpec(kind="literals", literals=tuple(literals))


def _strip_paired_slashes(expr: str) -> str:
    s = expr.strip()
    if len(s) >= 2 and s.startswith("/") and s.endswith("/") and s.count("/") == 2:
        return s[1:-1].strip()
    return s


def _split_rule_and_env(body: str) -> tuple[str, str]:
    """Split 'LHS -> RHS / ENV' without breaking paired phoneme slashes '/p/ -> /f/' (B1-8)."""
    if "->" not in body:
        return body, ""
    lhs_raw, after_arrow = body.split("->", 1)
    # Only search for environment slash AFTER '->'
    after_stripped = after_arrow.strip()
    # If RHS itself is wrapped in paired slashes with no trailing env: '/f/'
    if after_stripped.startswith("/") and after_stripped.endswith("/") and after_stripped.count("/") == 2:
        return f"{lhs_raw.strip()} -> {after_stripped[1:-1].strip()}", ""
    # If RHS is '/f/ / V _ V', find the closing slash of '/f/' then the env slash
    if after_stripped.startswith("/"):
        close_idx = after_stripped.find("/", 1)
        if close_idx != -1:
            rhs_clean = after_stripped[1:close_idx].strip()
            tail = after_stripped[close_idx + 1 :].strip()
            if tail.startswith("/"):
                return f"{lhs_raw.strip()} -> {rhs_clean}", tail[1:].strip()
            return f"{lhs_raw.strip()} -> {rhs_clean}", ""
    if "/" in after_arrow:
        rhs_part, env_part = after_arrow.split("/", 1)
        return f"{_strip_paired_slashes(lhs_raw)} -> {rhs_part.strip()}", env_part.strip()
    return f"{_strip_paired_slashes(lhs_raw)} -> {after_arrow.strip()}", ""


def _split_rule_env_and_exception(body: str) -> tuple[str, str, list[str]]:
    """Split ``LHS -> RHS / ENV // EXC1 // EXC2`` preserving paired phoneme slashes."""
    if "//" in body:
        main_body, *exc_parts = body.split("//")
        exc_list = [e.strip() for e in exc_parts if e.strip()]
    else:
        main_body = body
        exc_list = []
    rule_part, env_part = _split_rule_and_env(main_body)
    return rule_part, env_part, exc_list


def parse_sound_rule(line: str) -> SoundRuleAST:
    """Parse a single declarative ``sound ...`` line (rejects authoring directives)."""
    stripped = line.strip()
    if not stripped.lower().startswith("sound "):
        raise SoundRuleSyntaxError(f"Only 'sound' rules are supported at runtime: {line}")
    body = stripped[len("sound") :].strip()
    rule_part, env_part, exc_raw_list = _split_rule_env_and_exception(body)
    if "->" not in rule_part:
        raise SoundRuleSyntaxError(f"Expected '->' in sound rule: {line}")
    lhs_str, rhs_str = rule_part.split("->", 1)

    seen_captures: set[int] = set()
    target_elems = _parse_pattern_sequence(lhs_str, seen_captures=seen_captures)
    if not target_elems:
        raise SoundRuleSyntaxError(f"Empty target in sound rule: {line}")
    replacement = _parse_replacement(rhs_str)
    if replacement.kind == "features":
        eng = get_feature_engine()
        bad_feats = sorted(
            eng.normalise_feature_name(k)
            for k in replacement.features
            if eng.normalise_feature_name(k) in POSITIONAL_SYLLABLE_FEATURES
        )
        if bad_feats:
            joined = ", ".join(bad_feats)
            raise SoundRuleSyntaxError(
                f"Syllable-position feature(s) ({joined}) are matching conditions only and "
                f"cannot appear on the right-hand side of '->': {line}"
            )

    left_env: tuple[PatternElement, ...] = ()
    right_env: tuple[PatternElement, ...] = ()
    if env_part.strip():
        if "_" not in env_part:
            raise SoundRuleSyntaxError(f"Expected '_' placeholder in environment: {line}")
        left_str, right_str = env_part.split("_", 1)
        left_env = _parse_pattern_sequence(left_str, seen_captures=seen_captures)
        right_env = _parse_pattern_sequence(right_str, seen_captures=seen_captures)

    exceptions: list[tuple[tuple[PatternElement, ...], tuple[PatternElement, ...]]] = []
    for exc_str in exc_raw_list:
        if "_" not in exc_str:
            raise SoundRuleSyntaxError(f"Expected '_' placeholder in exception clause '// {exc_str}': {line}")
        el_str, er_str = exc_str.split("_", 1)
        exceptions.append(
            (
                _parse_pattern_sequence(el_str, seen_captures=seen_captures),
                _parse_pattern_sequence(er_str, seen_captures=seen_captures),
            )
        )

    return SoundRuleAST(
        target=target_elems,
        replacement=replacement,
        left_env=left_env,
        right_env=right_env,
        exceptions=tuple(exceptions),
        raw=stripped,
    )


def parse_sound_rules(text: str) -> list[SoundRuleAST]:
    """Parse one or more ``sound`` lines, skipping blanks and comments."""
    out: list[SoundRuleAST] = []
    for raw in text.splitlines():
        clean = raw.split("#", 1)[0].strip() if raw.lstrip().startswith("#") else raw.strip()
        if not clean:
            continue
        out.append(parse_sound_rule(clean))
    return out


def compute_metrical_stress(
    phones: list[str],
    stress_rule: str,
    engine: FeatureEngine,
    *,
    coda_weight: Literal["heavy", "light"] = "heavy",
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
    foot_type: Literal["none", "trochaic", "iambic"] = "none",
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right",
    foot_moraic: bool = False,
    extrametrical_edge: Literal["none", "final", "initial"] = "none",
    phonotactics: PhonotacticsProfile | None = None,
) -> tuple[set[int], set[int]]:
    """Return ``(primary_vowel_indices, secondary_vowel_indices)`` honouring feet & extrametricality."""
    explicit_primary: set[int] = set()
    explicit_secondary: set[int] = set()
    vowel_indices: list[int] = []
    for idx, p in enumerate(phones):
        if engine.matches(p, {"syl": True}):
            vowel_indices.append(idx)
            if p.startswith("\u02c8") or engine.matches(p, {"stress": True}):
                explicit_primary.add(idx)
            elif p.startswith("\u02cc") or engine.matches(p, {"secondary_stress": True}):
                explicit_secondary.add(idx)
        elif p.startswith("\u02c8"):
            for j in range(idx + 1, len(phones)):
                if engine.matches(phones[j], {"syl": True}):
                    explicit_primary.add(j)
                    break
        elif p.startswith("\u02cc"):
            for j in range(idx + 1, len(phones)):
                if engine.matches(phones[j], {"syl": True}):
                    explicit_secondary.add(j)
                    break

    if explicit_primary:
        return explicit_primary, explicit_secondary
    if stress_rule in {"none", "lexical"} or not vowel_indices:
        return set(), explicit_secondary

    syl = None
    if foot_type != "none" and foot_moraic:
        syl = syllabify_phones(phones, engine, phonotactics=phonotactics, coda_weight=coda_weight, diphthongs=diphthongs)
    elif stress_rule == "weight_sensitive" and (len(vowel_indices) >= 2 or (phonotactics is not None and phonotactics.onset_weight != "none")):
        syl = syllabify_phones(phones, engine, phonotactics=phonotactics, coda_weight=coda_weight, diphthongs=diphthongs)

    visible_pos = list(range(len(vowel_indices)))
    if len(vowel_indices) >= 2:
        if extrametrical_edge == "final":
            visible_pos = visible_pos[:-1]
        elif extrametrical_edge == "initial":
            visible_pos = visible_pos[1:]
    visible_vowels = [vowel_indices[k] for k in visible_pos]

    if not visible_vowels:
        return {vowel_indices[0]}, explicit_secondary

    if foot_type in {"trochaic", "iambic"}:
        weights = (
            [syl.syllable_weights[k] if k < len(syl.syllable_weights) else 1 for k in visible_pos]
            if (foot_moraic and syl is not None)
            else [1] * len(visible_pos)
        )
        feet: list[list[int]] = []
        if foot_direction == "right_to_left":
            j = len(visible_vowels) - 1
            while j >= 0:
                if foot_moraic and weights[j] >= 2:
                    feet.append([visible_vowels[j]])
                    j -= 1
                elif j - 1 >= 0 and not (foot_moraic and weights[j - 1] >= 2):
                    feet.append([visible_vowels[j - 1], visible_vowels[j]])
                    j -= 2
                else:
                    feet.append([visible_vowels[j]])
                    j -= 1
            feet.reverse()
        else:
            j = 0
            while j < len(visible_vowels):
                if foot_moraic and weights[j] >= 2:
                    feet.append([visible_vowels[j]])
                    j += 1
                elif j + 1 < len(visible_vowels) and not (foot_moraic and weights[j + 1] >= 2):
                    feet.append([visible_vowels[j], visible_vowels[j + 1]])
                    j += 2
                else:
                    feet.append([visible_vowels[j]])
                    j += 1
        heads = [ft[0] if foot_type == "trochaic" else ft[-1] for ft in feet if ft]
        if not heads:
            return {visible_vowels[0]}, explicit_secondary
        right_primary = stress_rule in {"penultimate", "ultimate", "antepenultimate", "weight_sensitive"}
        primary_v = heads[-1] if right_primary else heads[0]
        sec_vs = {h for h in heads if h != primary_v} | explicit_secondary
        return {primary_v}, sec_vs

    if len(visible_vowels) == 1:
        return {visible_vowels[0]}, explicit_secondary
    if stress_rule == "initial":
        return {visible_vowels[0]}, explicit_secondary
    if stress_rule == "ultimate":
        return {visible_vowels[-1]}, explicit_secondary
    if stress_rule == "antepenultimate":
        return {visible_vowels[-3] if len(visible_vowels) >= 3 else visible_vowels[0]}, explicit_secondary
    if (
        stress_rule == "weight_sensitive"
        and syl is not None
        and phonotactics is not None
        and phonotactics.onset_weight != "none"
    ):
        best_pos = max(
            visible_pos,
            key=lambda k: (syl.syllable_weights[k] if k < len(syl.syllable_weights) else 1, -k),
        )
        return {vowel_indices[best_pos]}, explicit_secondary
    if stress_rule == "weight_sensitive" and len(visible_vowels) >= 3 and syl is not None:
        penult_pos = visible_pos[-2]
        if penult_pos < len(syl.syllable_weights) and syl.syllable_weights[penult_pos] >= 2:
            return {visible_vowels[-2]}, explicit_secondary
        return {visible_vowels[-3]}, explicit_secondary
    return {visible_vowels[-2]}, explicit_secondary


def compute_stressed_vowel_indices(
    phones: list[str],
    stress_rule: str,
    engine: FeatureEngine,
    coda_weight: Literal["heavy", "light"] = "heavy",
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
    foot_type: Literal["none", "trochaic", "iambic"] = "none",
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right",
    foot_moraic: bool = False,
    extrametrical_edge: Literal["none", "final", "initial"] = "none",
) -> set[int]:
    """Identify stressed vowel indices via explicit marks or phonological stress_rule."""
    primary, _ = compute_metrical_stress(
        phones,
        stress_rule,
        engine,
        coda_weight=coda_weight,
        diphthongs=diphthongs,
        foot_type=foot_type,
        foot_direction=foot_direction,
        foot_moraic=foot_moraic,
        extrametrical_edge=extrametrical_edge,
    )
    return primary


def _segment_matches_literal(
    phone: str,
    lit: str,
    engine: FeatureEngine,
) -> bool:
    """Strict segmental modifier matching for literal & set elements (B1-2)."""
    p_seg = parse_segment(phone)
    l_seg = parse_segment(lit)
    if p_seg.parts != l_seg.parts or p_seg.tie != l_seg.tie:
        return False
    if p_seg.pre_gesture != l_seg.pre_gesture or p_seg.offglide != l_seg.offglide:
        return False
    if p_seg.part_diacritics != l_seg.part_diacritics:
        return False
    if p_seg.release_mods != l_seg.release_mods:
        return False

    is_vowel = bool(engine.get_features(phone).get("syl")) and not l_seg.is_diphthong or l_seg.is_diphthong
    if is_vowel and l_seg.parts and len(l_seg.parts) == 1:
        # For vowels: long & nasalised match transparently when omitted on bare vowel literal,
        # but strictly if specified on LHS (so 'sound a -> e' matches a, aː, ã, while 'sound aː -> e' only matches aː).
        if l_seg.length and p_seg.length != l_seg.length:
            return False
        l_mods = set(l_seg.modifiers)
        p_mods = set(p_seg.modifiers)
        if "nasalised" in l_mods and "nasalised" not in p_mods:
            return False
        # Any other segmental modifier (creaky, breathy, devoiced, etc.) must match strictly
        if (l_mods - {"nasalised"}) != (p_mods - {"nasalised"}):
            return False
    else:
        # For consonants: EVERY segmental modifier (ʲ, ʷ, ʼ, ̥, ʰ, ˠ, ˤ, ː, etc.) must match strictly!
        if p_seg.modifiers != l_seg.modifiers:
            return False
        if l_seg.length and p_seg.length != l_seg.length:
            return False
        if not l_seg.length and p_seg.length in {"long", "overlong"}:
            return False

    # Floating prosody (tone, downstep, stress) transparent unless specified on LHS
    if l_seg.tone is not None and p_seg.tone != l_seg.tone:
        return False
    if l_seg.downstep and not p_seg.downstep:
        return False
    if l_seg.stress and p_seg.stress != l_seg.stress:
        return False
    return True


def _preserve_prosody_on_literal(
    src_phone: str,
    lhs_lit: str | None,
    dst_lit: str,
    engine: FeatureEngine,
) -> str:
    """Carry over floating prosody & unaffected vowel length/nasality on literal replacements (B1-3)."""
    s_seg = parse_segment(src_phone)
    d_seg = parse_segment(dst_lit)
    l_seg = parse_segment(lhs_lit) if lhs_lit else None

    src_is_v = bool(engine.get_features(src_phone).get("syl"))
    dst_is_v = bool(engine.get_features(dst_lit).get("syl"))

    new_mods = set(d_seg.modifiers)
    new_length = d_seg.length
    new_tone = d_seg.tone
    new_downstep = d_seg.downstep
    new_stress = d_seg.stress

    # Preserve floating prosody unless explicitly specified on LHS or RHS
    if new_stress == "" and s_seg.stress and (l_seg is None or not l_seg.stress):
        new_stress = s_seg.stress
    if new_tone is None and s_seg.tone is not None and (l_seg is None or l_seg.tone is None):
        new_tone = s_seg.tone
    if not new_downstep and s_seg.downstep and (l_seg is None or not l_seg.downstep):
        new_downstep = True

    # Preserve vowel length & nasalisation when replacing vowel -> vowel and LHS/RHS didn't specify them
    if src_is_v and dst_is_v:
        if not d_seg.length and s_seg.length and (l_seg is None or not l_seg.length):
            new_length = s_seg.length
        if (
            "nasalised" not in d_seg.modifiers
            and "nasalised" in s_seg.modifiers
            and (l_seg is None or "nasalised" not in l_seg.modifiers)
        ):
            new_mods.add("nasalised")

    return d_seg.with_updates(
        modifiers=frozenset(new_mods),
        length=new_length,
        tone=new_tone,
        downstep=new_downstep,
        stress=new_stress,
    ).canonical_str(ipa_tone_style="chao", include_prosody=True)


def _match_single_element(
    phones: list[str],
    idx: int,
    elem: PatternElement,
    stressed_indices: set[int],
    engine: FeatureEngine,
    syl_analysis: SyllableAnalysis | None = None,
    secondary_stressed_indices: set[int] | None = None,
    alpha_env: dict[str, bool] | None = None,
    captures: dict[int, list[str]] | None = None,
) -> bool:
    if idx < 0 or idx >= len(phones):
        return False
    phone = phones[idx]
    if elem.kind == "wildcard":
        if captures is not None and elem.capture_index is not None:
            captures.setdefault(elem.capture_index, []).append(phone)
        return True
    if elem.kind == "backref":
        if captures is None or elem.capture_index is None:
            return False
        bound = captures.get(elem.capture_index)
        if not bound:
            return False
        return _segment_matches_literal(phone, bound[-1], engine)
    if elem.kind == "literal":
        ok = _segment_matches_literal(phone, elem.literal, engine)
        if ok and captures is not None and elem.capture_index is not None:
            captures.setdefault(elem.capture_index, []).append(phone)
        return ok
    if elem.kind == "set":
        ok = any(_segment_matches_literal(phone, choice, engine) for choice in elem.choices)
        if ok and captures is not None and elem.capture_index is not None:
            captures.setdefault(elem.capture_index, []).append(phone)
        return ok
    if elem.kind == "features":
        for k, expected in elem.features.items():
            norm_k = engine.normalise_feature_name(k)
            if norm_k == "stress":
                if (idx in stressed_indices) != expected:
                    return False
            elif norm_k == "secondary_stress":
                if (idx in (secondary_stressed_indices or set())) != expected:
                    return False
            elif norm_k in POSITIONAL_SYLLABLE_FEATURES:
                if syl_analysis is None:
                    return False
                if norm_k == "onset":
                    actual = idx in syl_analysis.onset_indices
                elif norm_k == "coda":
                    actual = idx in syl_analysis.coda_indices
                elif norm_k == "nucleus":
                    actual = idx in syl_analysis.nucleus_indices
                elif norm_k == "open":
                    actual = idx in syl_analysis.open_syllable_indices
                else:  # "closed"
                    actual = idx in syl_analysis.closed_syllable_indices
                if actual != expected:
                    return False
            else:
                if not engine.matches(phone, {norm_k: expected}):
                    return False
        if elem.alpha_features:
            p_feats = engine.get_features(phone)
            for raw_k, (var_name, polarity) in elem.alpha_features.items():
                norm_k = engine.normalise_feature_name(raw_k)
                actual_val = bool(p_feats.get(norm_k, False))
                req_var_val = actual_val if polarity else (not actual_val)
                if alpha_env is not None:
                    if var_name in alpha_env:
                        if alpha_env[var_name] != req_var_val:
                            return False
                    else:
                        alpha_env[var_name] = req_var_val
        if captures is not None and elem.capture_index is not None:
            captures.setdefault(elem.capture_index, []).append(phone)
        return True
    return False


def _match_pattern_forward_states(
    phones: list[str],
    pos: int,
    pattern: tuple[PatternElement, ...],
    pat_idx: int,
    stressed_indices: set[int],
    engine: FeatureEngine,
    boundary_set: frozenset[int] = frozenset(),
    syl_analysis: SyllableAnalysis | None = None,
    secondary_stressed_indices: set[int] | None = None,
    alpha_env: dict[str, bool] | None = None,
    captures: dict[int, list[str]] | None = None,
    implicit_captures: list[tuple[int, int]] | None = None,
) -> list[tuple[int, dict[str, bool], dict[int, list[str]]]]:
    base_alpha = dict(alpha_env) if alpha_env is not None else {}
    base_caps = {k: list(v) for k, v in captures.items()} if captures is not None else {}
    if pat_idx == len(pattern):
        return [(pos, base_alpha, base_caps)]
    elem = pattern[pat_idx]
    if elem.kind == "boundary":
        if pos == len(phones):
            return _match_pattern_forward_states(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, base_alpha, base_caps, implicit_captures,
            )
        return []
    if elem.kind == "morpheme_boundary":
        if pos in boundary_set or pos == len(phones):
            return _match_pattern_forward_states(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, base_alpha, base_caps, implicit_captures,
            )
        return []
    if elem.kind == "syllable_boundary":
        if (syl_analysis is not None and pos in syl_analysis.boundaries) or pos == len(phones):
            return _match_pattern_forward_states(
                phones, pos, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, base_alpha, base_caps, implicit_captures,
            )
        return []
    if elem.repeat_star:
        states: list[tuple[int, dict[str, bool], dict[int, list[str]]]] = []
        cur = pos
        run_alpha = dict(base_alpha)
        run_caps = {k: list(v) for k, v in base_caps.items()}
        states.extend(
            _match_pattern_forward_states(
                phones, cur, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, run_alpha, run_caps, implicit_captures,
            )
        )
        while cur < len(phones):
            step_alpha = dict(run_alpha)
            step_caps = {k: list(v) for k, v in run_caps.items()}
            if not _match_single_element(
                phones, cur, elem, stressed_indices, engine, syl_analysis,
                secondary_stressed_indices, step_alpha, step_caps,
            ):
                break
            cur += 1
            run_alpha = step_alpha
            run_caps = step_caps
            states.extend(
                _match_pattern_forward_states(
                    phones, cur, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
                    secondary_stressed_indices, run_alpha, run_caps, implicit_captures,
                )
            )
        return states
    if _match_single_element(
        phones, pos, elem, stressed_indices, engine, syl_analysis,
        secondary_stressed_indices, base_alpha, base_caps,
    ):
        if implicit_captures is not None:
            implicit_captures.append((pos, pos + 1))
        return _match_pattern_forward_states(
            phones, pos + 1, pattern, pat_idx + 1, stressed_indices, engine, boundary_set, syl_analysis,
            secondary_stressed_indices, base_alpha, base_caps, implicit_captures,
        )
    return []


def _match_pattern_forward(
    phones: list[str],
    pos: int,
    pattern: tuple[PatternElement, ...],
    pat_idx: int,
    stressed_indices: set[int],
    engine: FeatureEngine,
    boundary_set: frozenset[int] = frozenset(),
    syl_analysis: SyllableAnalysis | None = None,
    secondary_stressed_indices: set[int] | None = None,
) -> list[int]:
    return [
        end_pos
        for end_pos, _, _ in _match_pattern_forward_states(
            phones, pos, pattern, pat_idx, stressed_indices, engine, boundary_set, syl_analysis,
            secondary_stressed_indices,
        )
    ]


def _match_pattern_backward(
    phones: list[str],
    pos: int,
    pattern: tuple[PatternElement, ...],
    pat_idx: int,
    stressed_indices: set[int],
    engine: FeatureEngine,
    boundary_set: frozenset[int] = frozenset(),
    syl_analysis: SyllableAnalysis | None = None,
    secondary_stressed_indices: set[int] | None = None,
    alpha_env: dict[str, bool] | None = None,
    captures: dict[int, list[str]] | None = None,
) -> bool:
    base_alpha = dict(alpha_env) if alpha_env is not None else None
    base_caps = {k: list(v) for k, v in captures.items()} if captures is not None else None
    if pat_idx < 0:
        if alpha_env is not None and base_alpha is not None:
            alpha_env.update(base_alpha)
        if captures is not None and base_caps is not None:
            captures.clear()
            captures.update(base_caps)
        return True
    elem = pattern[pat_idx]
    if elem.kind == "boundary":
        if pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, alpha_env, captures,
            )
        return False
    if elem.kind == "morpheme_boundary":
        if pos in boundary_set or pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, alpha_env, captures,
            )
        return False
    if elem.kind == "syllable_boundary":
        if (syl_analysis is not None and pos in syl_analysis.boundaries) or pos == 0:
            return _match_pattern_backward(
                phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, alpha_env, captures,
            )
        return False
    if elem.repeat_star:
        try_alpha = dict(base_alpha) if base_alpha is not None else None
        try_caps = {k: list(v) for k, v in base_caps.items()} if base_caps is not None else None
        if _match_pattern_backward(
            phones, pos, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
            secondary_stressed_indices, try_alpha, try_caps,
        ):
            if alpha_env is not None and try_alpha is not None:
                alpha_env.update(try_alpha)
            if captures is not None and try_caps is not None:
                captures.clear()
                captures.update(try_caps)
            return True
        cur = pos
        run_alpha = dict(base_alpha) if base_alpha is not None else None
        run_caps = {k: list(v) for k, v in base_caps.items()} if base_caps is not None else None
        while cur > 0:
            step_alpha = dict(run_alpha) if run_alpha is not None else None
            step_caps = {k: list(v) for k, v in run_caps.items()} if run_caps is not None else None
            if not _match_single_element(
                phones, cur - 1, elem, stressed_indices, engine, syl_analysis,
                secondary_stressed_indices, step_alpha, step_caps,
            ):
                break
            cur -= 1
            run_alpha = step_alpha
            run_caps = step_caps
            try_alpha = dict(run_alpha) if run_alpha is not None else None
            try_caps = {k: list(v) for k, v in run_caps.items()} if run_caps is not None else None
            if _match_pattern_backward(
                phones, cur, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
                secondary_stressed_indices, try_alpha, try_caps,
            ):
                if alpha_env is not None and try_alpha is not None:
                    alpha_env.update(try_alpha)
                if captures is not None and try_caps is not None:
                    captures.clear()
                    captures.update(try_caps)
                return True
        return False
    if pos > 0 and _match_single_element(
        phones, pos - 1, elem, stressed_indices, engine, syl_analysis,
        secondary_stressed_indices, base_alpha, base_caps,
    ):
        if _match_pattern_backward(
            phones, pos - 1, pattern, pat_idx - 1, stressed_indices, engine, boundary_set, syl_analysis,
            secondary_stressed_indices, base_alpha, base_caps,
        ):
            if alpha_env is not None and base_alpha is not None:
                alpha_env.update(base_alpha)
            if captures is not None and base_caps is not None:
                captures.clear()
                captures.update(base_caps)
            return True
    return False


def _resolve_alpha_muts(
    static_feats: dict[str, bool],
    alpha_feats: dict[str, tuple[str, bool]],
    alpha_env: dict[str, bool],
) -> dict[str, bool]:
    merged = dict(static_feats)
    for fk, (var_name, polarity) in alpha_feats.items():
        if var_name in alpha_env:
            val = alpha_env[var_name]
            merged[fk] = val if polarity else (not val)
    return merged


def _emit_rule_replacement(
    phones: list[str],
    start: int,
    matched_end: int,
    rule: SoundRuleAST,
    alpha_env: dict[str, bool],
    captures: dict[int, list[str]],
    engine: FeatureEngine,
) -> list[str]:
    rep = rule.replacement
    if rep.kind == "zero":
        return []
    if rep.kind == "literals":
        if (matched_end - start) == 1 and len(rep.literals) == 1:
            lhs_lit = (
                rule.target[0].literal
                if len(rule.target) == 1 and rule.target[0].kind == "literal"
                else None
            )
            return [_preserve_prosody_on_literal(phones[start], lhs_lit, rep.literals[0], engine)]
        return list(rep.literals)
    if rep.kind == "features":
        muts = _resolve_alpha_muts(rep.features, rep.alpha_features, alpha_env)
        return [engine.apply_features(phones[j], muts) for j in range(start, matched_end)]
    if rep.kind == "template":
        emitted: list[str] = []
        for item in rep.template_items:
            if item.kind == "literal":
                emitted.append(item.literal)
            elif item.kind == "capture" and item.capture_index is not None:
                captured = captures.get(item.capture_index, [])
                muts = _resolve_alpha_muts(item.features, item.alpha_features, alpha_env)
                if muts:
                    emitted.extend(engine.apply_features(cp, muts) for cp in captured)
                else:
                    emitted.extend(captured)
        return emitted
    return []


def _try_match_rule_at(
    phones: list[str],
    i: int,
    rule: SoundRuleAST,
    stressed: set[int],
    sec_stressed: set[int],
    eng: FeatureEngine,
    bset: frozenset[int],
    syl_analysis: SyllableAnalysis | None,
) -> tuple[int, dict[str, bool], dict[int, list[str]]] | None:
    states = _match_pattern_forward_states(
        phones, i, rule.target, 0, stressed, eng, bset, syl_analysis, sec_stressed
    )
    has_explicit_caps = any(el.capture_index is not None for el in rule.target)
    for end_pos, st_alpha, st_caps in states:
        work_alpha = dict(st_alpha)
        work_caps = {k: list(v) for k, v in st_caps.items()}
        if not has_explicit_caps and (end_pos - i) == len(rule.target):
            for idx_k in range(len(rule.target)):
                work_caps.setdefault(idx_k + 1, [phones[i + idx_k]])
        left_ok = _match_pattern_backward(
            phones, i, rule.left_env, len(rule.left_env) - 1, stressed, eng, bset, syl_analysis,
            sec_stressed, work_alpha, work_caps,
        )
        if not left_ok:
            continue
        right_states = _match_pattern_forward_states(
            phones, end_pos, rule.right_env, 0, stressed, eng, bset, syl_analysis,
            sec_stressed, work_alpha, work_caps,
        )
        if not right_states:
            continue
        _, final_alpha, final_caps = right_states[0]
        # Exception clauses (// exc_left _ exc_right): skip match if ANY exception matches
        blocked = False
        for exc_left, exc_right in rule.exceptions:
            ea = dict(final_alpha)
            ec = {k: list(v) for k, v in final_caps.items()}
            if _match_pattern_backward(
                phones, i, exc_left, len(exc_left) - 1, stressed, eng, bset, syl_analysis,
                sec_stressed, ea, ec,
            ) and bool(
                _match_pattern_forward_states(
                    phones, end_pos, exc_right, 0, stressed, eng, bset, syl_analysis,
                    sec_stressed, ea, ec,
                )
            ):
                blocked = True
                break
        if blocked:
            continue
        return end_pos, final_alpha, final_caps
    return None


def apply_sound_rule_to_phones_with_boundaries(
    phones: list[str],
    rule: SoundRuleAST,
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    morpheme_boundaries: list[int] | None = None,
    prefix_len: int = 0,
    phonotactics: PhonotacticsProfile | None = None,
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
    foot_type: Literal["none", "trochaic", "iambic"] = "none",
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right",
    foot_moraic: bool = False,
    extrametrical_edge: Literal["none", "final", "initial"] = "none",
) -> tuple[list[str], list[int], int]:
    """Apply a SoundRuleAST while remapping internal morpheme boundary indices and prefix length."""
    eng = engine or get_feature_engine()
    in_bnds = list(morpheme_boundaries or [])
    bset = frozenset(b for b in in_bnds if 0 < b < len(phones))
    if not phones and rule.target[0].kind != "zero":
        return list(phones), [], 0

    stressed, sec_stressed = compute_metrical_stress(
        phones,
        stress_rule,
        eng,
        phonotactics=phonotactics,
        diphthongs=diphthongs,
        foot_type=foot_type,
        foot_direction=foot_direction,
        foot_moraic=foot_moraic,
        extrametrical_edge=extrametrical_edge,
    )
    syl_analysis = (
        syllabify_phones(phones, eng, phonotactics, diphthongs=diphthongs)
        if rule_uses_syllable_info(rule, eng)
        else None
    )
    old_to_new: dict[int, int] = {}

    if len(rule.target) == 1 and rule.target[0].kind == "zero":
        if rule.replacement.kind == "zero":
            return list(phones), [b for b in in_bnds if 0 < b < len(phones)], prefix_len
        right_starts_boundary = bool(
            rule.right_env
            and rule.right_env[0].kind in {"morpheme_boundary", "syllable_boundary"}
        )
        out: list[str] = []
        i = 0
        while i <= len(phones):
            work_alpha: dict[str, bool] = {}
            work_caps: dict[int, list[str]] = {}
            left_ok = _match_pattern_backward(
                phones, i, rule.left_env, len(rule.left_env) - 1, stressed, eng, bset, syl_analysis,
                sec_stressed, work_alpha, work_caps,
            )
            r_states = _match_pattern_forward_states(
                phones, i, rule.right_env, 0, stressed, eng, bset, syl_analysis,
                sec_stressed, work_alpha, work_caps,
            ) if left_ok else []
            blocked = False
            if r_states:
                _, f_alpha, f_caps = r_states[0]
                for exc_left, exc_right in rule.exceptions:
                    ea = dict(f_alpha)
                    ec = {k: list(v) for k, v in f_caps.items()}
                    if _match_pattern_backward(
                        phones, i, exc_left, len(exc_left) - 1, stressed, eng, bset, syl_analysis,
                        sec_stressed, ea, ec,
                    ) and bool(
                        _match_pattern_forward_states(
                            phones, i, exc_right, 0, stressed, eng, bset, syl_analysis,
                            sec_stressed, ea, ec,
                        )
                    ):
                        blocked = True
                        break
            if not right_starts_boundary:
                old_to_new[i] = len(out)
            if left_ok and r_states and not blocked and rule.replacement.kind == "literals":
                out.extend(rule.replacement.literals)
            if right_starts_boundary:
                old_to_new[i] = len(out)
            if i < len(phones):
                out.append(phones[i])
            i += 1
        new_bnds = sorted(
            {old_to_new[b] for b in in_bnds if b in old_to_new and 0 < old_to_new[b] < len(out)}
        )
        new_plen = old_to_new.get(prefix_len, prefix_len) if prefix_len > 0 else 0
        return out, new_bnds, new_plen

    out_phones: list[str] = []
    i = 0
    n = len(phones)
    while i < n:
        old_to_new[i] = len(out_phones)
        match = _try_match_rule_at(phones, i, rule, stressed, sec_stressed, eng, bset, syl_analysis)
        if match is None:
            out_phones.append(phones[i])
            i += 1
            continue
        matched_end, final_alpha, final_caps = match
        for k in range(i + 1, matched_end):
            old_to_new[k] = len(out_phones)
        out_phones.extend(
            _emit_rule_replacement(phones, i, matched_end, rule, final_alpha, final_caps, eng)
        )
        i = matched_end
    old_to_new[n] = len(out_phones)

    new_bnds = sorted(
        {old_to_new[b] for b in in_bnds if b in old_to_new and 0 < old_to_new[b] < len(out_phones)}
    )
    new_plen = min(len(out_phones), old_to_new.get(prefix_len, prefix_len)) if prefix_len > 0 else 0
    return out_phones, new_bnds, new_plen


def apply_simultaneous_sound_rules_with_boundaries(
    phones: list[str],
    rules: list[SoundRuleAST] | tuple[SoundRuleAST, ...],
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    morpheme_boundaries: list[int] | None = None,
    prefix_len: int = 0,
    phonotactics: PhonotacticsProfile | None = None,
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
    foot_type: Literal["none", "trochaic", "iambic"] = "none",
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right",
    foot_moraic: bool = False,
    extrametrical_edge: Literal["none", "final", "initial"] = "none",
) -> tuple[list[str], list[int], int]:
    """Evaluate all *rules* simultaneously against the pre-block snapshot of *phones*."""
    eng = engine or get_feature_engine()
    in_bnds = list(morpheme_boundaries or [])
    bset = frozenset(b for b in in_bnds if 0 < b < len(phones))
    if not rules or not phones:
        return list(phones), [b for b in in_bnds if 0 < b < len(phones)], prefix_len

    stressed, sec_stressed = compute_metrical_stress(
        phones,
        stress_rule,
        eng,
        phonotactics=phonotactics,
        diphthongs=diphthongs,
        foot_type=foot_type,
        foot_direction=foot_direction,
        foot_moraic=foot_moraic,
        extrametrical_edge=extrametrical_edge,
    )
    needs_syl = any(rule_uses_syllable_info(r, eng) for r in rules)
    syl_analysis = syllabify_phones(phones, eng, phonotactics, diphthongs=diphthongs) if needs_syl else None

    old_to_new: dict[int, int] = {}
    out_phones: list[str] = []
    i = 0
    n = len(phones)
    while i < n:
        old_to_new[i] = len(out_phones)
        matched_rule: SoundRuleAST | None = None
        matched_data: tuple[int, dict[str, bool], dict[int, list[str]]] | None = None
        for r in rules:
            if len(r.target) == 1 and r.target[0].kind == "zero":
                continue
            cand = _try_match_rule_at(phones, i, r, stressed, sec_stressed, eng, bset, syl_analysis)
            if cand is not None:
                matched_rule = r
                matched_data = cand
                break
        if matched_rule is None or matched_data is None:
            out_phones.append(phones[i])
            i += 1
            continue
        matched_end, final_alpha, final_caps = matched_data
        for k in range(i + 1, matched_end):
            old_to_new[k] = len(out_phones)
        out_phones.extend(
            _emit_rule_replacement(phones, i, matched_end, matched_rule, final_alpha, final_caps, eng)
        )
        i = matched_end
    old_to_new[n] = len(out_phones)

    new_bnds = sorted(
        {old_to_new[b] for b in in_bnds if b in old_to_new and 0 < old_to_new[b] < len(out_phones)}
    )
    new_plen = min(len(out_phones), old_to_new.get(prefix_len, prefix_len)) if prefix_len > 0 else 0
    return out_phones, new_bnds, new_plen


def apply_simultaneous_sound_rules(
    phones: list[str],
    rules: list[SoundRuleAST] | tuple[SoundRuleAST, ...],
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    phonotactics: PhonotacticsProfile | None = None,
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
) -> list[str]:
    """Convenience wrapper evaluating *rules* simultaneously against *phones*."""
    out, _, _ = apply_simultaneous_sound_rules_with_boundaries(
        phones, rules, stress_rule, engine, phonotactics=phonotactics, diphthongs=diphthongs
    )
    return out


def _apply_tone_sandhi_to_tbu_sequence(
    tbu_tones: list[str | None],
    rules: list[ToneSandhiRule],
    domain: Literal["word", "phrase"],
) -> list[str | None]:
    active = [r for r in rules if r.domain == domain]
    if not active or not tbu_tones:
        return list(tbu_tones)
    orig = list(tbu_tones)
    out = list(tbu_tones)
    n = len(orig)
    for idx in range(n):
        cur_t = orig[idx]
        if cur_t is None:
            continue
        left_t = "#" if idx == 0 else orig[idx - 1]
        right_t = "#" if idx == n - 1 else orig[idx + 1]
        for rule in active:
            if cur_t != rule.target_tone:
                continue
            if rule.left_tone is not None and left_t != rule.left_tone:
                continue
            if rule.right_tone is not None and right_t != rule.right_tone:
                continue
            out[idx] = rule.replacement_tone
            break
    return out


def _update_phone_tone(phone: str, new_spec: str | None, engine: FeatureEngine) -> str:
    if new_spec is None:
        return phone
    if new_spec == "":
        return engine.apply_features(phone, {"tone": False})
    if new_spec == "downstep":
        return engine.apply_features(phone, {"downstep": True})
    if new_spec == "upstep":
        return engine.apply_features(phone, {"upstep": True})
    feat = TONE_TO_FEATURE.get(new_spec)
    if feat:
        return engine.apply_features(phone, {feat: True})
    return phone


def apply_tone_sandhi(
    phones: list[str],
    rules: list[ToneSandhiRule],
    engine: FeatureEngine | None = None,
    *,
    domain: Literal["word", "phrase"] = "word",
) -> list[str]:
    """Apply declarative tone sandhi rules across tone-bearing units in *phones*."""
    if not rules or not phones:
        return list(phones)
    eng = engine or get_feature_engine()
    tbu_idxs = [i for i, p in enumerate(phones) if eng.matches(p, {"syl": True}) or eng.extract_tone(p) is not None]
    if not tbu_idxs:
        return list(phones)
    orig_tones = [eng.extract_tone(phones[i]) for i in tbu_idxs]
    new_tones = _apply_tone_sandhi_to_tbu_sequence(orig_tones, rules, domain)
    if new_tones == orig_tones:
        return list(phones)
    out = list(phones)
    for pos, phone_idx in enumerate(tbu_idxs):
        if new_tones[pos] != orig_tones[pos]:
            out[phone_idx] = _update_phone_tone(out[phone_idx], new_tones[pos], eng)
    return out


def apply_phrase_tone_sandhi(
    word_phones: list[list[str]],
    rules: list[ToneSandhiRule],
    engine: FeatureEngine | None = None,
) -> list[list[str]]:
    """Apply phrase-domain tone sandhi across adjacent words in a rendered clause."""
    if not rules or not word_phones:
        return [list(w) for w in word_phones]
    eng = engine or get_feature_engine()
    flat_refs: list[tuple[int, int]] = []
    flat_tones: list[str | None] = []
    for w_i, w in enumerate(word_phones):
        for p_i, p in enumerate(w):
            if eng.matches(p, {"syl": True}) or eng.extract_tone(p) is not None:
                flat_refs.append((w_i, p_i))
                flat_tones.append(eng.extract_tone(p))
    if not flat_tones:
        return [list(w) for w in word_phones]
    new_tones = _apply_tone_sandhi_to_tbu_sequence(flat_tones, rules, "phrase")
    out = [list(w) for w in word_phones]
    for pos, (w_i, p_i) in enumerate(flat_refs):
        if new_tones[pos] != flat_tones[pos]:
            out[w_i][p_i] = _update_phone_tone(out[w_i][p_i], new_tones[pos], eng)
    return out


def apply_sound_rule_to_phones(
    phones: list[str],
    rule: SoundRuleAST,
    stress_rule: str = "penultimate",
    engine: FeatureEngine | None = None,
    phonotactics: PhonotacticsProfile | None = None,
    diphthongs: list[str] | tuple[str, ...] | set[str] | None = None,
    foot_type: Literal["none", "trochaic", "iambic"] = "none",
    foot_direction: Literal["left_to_right", "right_to_left"] = "left_to_right",
    foot_moraic: bool = False,
    extrametrical_edge: Literal["none", "final", "initial"] = "none",
) -> list[str]:
    """Apply a single SoundRuleAST left-to-right to an IPA phone list."""
    out, _, _ = apply_sound_rule_to_phones_with_boundaries(
        phones,
        rule,
        stress_rule,
        engine,
        phonotactics=phonotactics,
        diphthongs=diphthongs,
        foot_type=foot_type,
        foot_direction=foot_direction,
        foot_moraic=foot_moraic,
        extrametrical_edge=extrametrical_edge,
    )
    return out
