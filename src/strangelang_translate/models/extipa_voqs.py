"""Clinical ExtIPA VoQS spans and connected-speech uncertainty annotation parser.

Voice Quality Symbols (VoQS) spans such as ``{V ... V}``, ``{F ... F}``,
``{W ... W}``, ``{L̝ ... L̝}``, and ``{L̞ ... L̞}`` as well as connected-speech
uncertainty markers (``((...))``, ``(.)``, ``(ʃ)``, ``◯``, ``Ⓒ``, ``Ⓥ``) are
transcription-annotation wrappers. They MUST never be stored inside a
language's phoneme inventory (``PhonologyConfig.consonants`` / ``vowels``).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

VOQS_QUALITY_CODES: dict[str, str] = {
    "V": "Modal voice",
    "F": "Falsetto",
    "W": "Whispery voice",
    "C": "Creaky voice",
    "B": "Breathy voice",
    "H": "Harsh voice",
    "L\u031d": "Raised larynx",
    "L\u031e": "Lowered larynx",
    "V\u0324": "Breathy modal voice",
    "V\u0330": "Creaky modal voice",
    "V\u0303": "Nasalised voice",
    "V\u034a": "Denasal voice",
    "J": "Jaw setting",
    "Ł": "Pharyngealised voice",
}

INDETERMINATE_SYMBOLS: dict[str, str] = {
    "\u25ef": "Indeterminate segment",
    "\u24b8": "Indeterminate consonant",
    "\u24cb": "Indeterminate vowel",
    "\u24c5": "Indeterminate plosive",
    "\u24bb": "Indeterminate fricative",
    "\u24c3": "Indeterminate nasal",
    "\u24c7": "Indeterminate rhotic/liquid",
    "\u24c8": "Indeterminate sibilant/syllable",
    "\u24c1": "Indeterminate lateral",
    "\u24bc": "Indeterminate glide",
    "\u24cc": "Indeterminate word",
}

_WRAPPER_CHARS: frozenset[str] = frozenset(
    {"{", "}", "(", ")"} | set(INDETERMINATE_SYMBOLS.keys())
)

_VOQS_SPAN_RE = re.compile(
    r"\{(?P<open>[A-Za-zŁ][\u0300-\u036f\u1ab0-\u1aff]*[1-3!]*(?:!)?)\s+(?P<body>.*?)\s+(?P<close>[A-Za-zŁ][\u0300-\u036f\u1ab0-\u1aff]*[1-3!]*(?:!)?)\}"
)
_TOKEN_ANNOTATION_RE = re.compile(
    r"(?P<unint>\(\(.*?\)\))"
    r"|(?P<pause>\(\.+\))"
    r"|(?P<uncertain>\([^()\s]+\))"
    r"|(?P<indet>[\u25ef\u24b8\u24cb\u24c5\u24bb\u24c3\u24c7\u24c8\u24c1\u24bc\u24cc])"
)


class TranscriptionSpan(BaseModel):
    """One parsed stretch of clinical / connected-speech ExtIPA transcription."""

    kind: Literal["segments", "voqs", "uncertain", "pause", "unintelligible", "indeterminate"]
    text: str
    quality: str = ""
    label: str = ""


class ParsedTranscription(BaseModel):
    """Structured result of parsing a clinical ExtIPA / VoQS transcription string."""

    raw: str
    spans: list[TranscriptionSpan] = Field(default_factory=list)
    clean_segments: list[str] = Field(default_factory=list)


def contains_transcription_wrapper(symbol: str) -> bool:
    """Return True if *symbol* contains VoQS braces or uncertainty annotation wrappers."""
    return any(ch in _WRAPPER_CHARS for ch in symbol)


def validate_inventory_symbol_not_voqs(symbol: str) -> None:
    """Reject VoQS spans and connected-speech uncertainty tokens from phoneme inventories."""
    if contains_transcription_wrapper(symbol):
        raise ValueError(
            f"'{symbol}' contains VoQS or connected-speech uncertainty wrappers. "
            "These are clinical transcription annotations and cannot be stored as phoneme inventory segments."
        )


def _segment_plain(text: str) -> list[str]:
    from strangelang_translate.models.phonology import IPASegmenter

    stripped = text.strip()
    if not stripped:
        return []
    return IPASegmenter.segment(stripped)


def _parse_inline_annotations(text: str) -> tuple[list[TranscriptionSpan], list[str]]:
    spans: list[TranscriptionSpan] = []
    segs: list[str] = []
    pos = 0
    for match in _TOKEN_ANNOTATION_RE.finditer(text):
        if match.start() > pos:
            chunk = text[pos : match.start()]
            if chunk.strip():
                spans.append(TranscriptionSpan(kind="segments", text=chunk.strip()))
                segs.extend(_segment_plain(chunk))
        if match.group("unint") is not None:
            raw_u = match.group("unint")
            spans.append(
                TranscriptionSpan(
                    kind="unintelligible",
                    text=raw_u,
                    label="Unintelligible stretch",
                )
            )
        elif match.group("pause") is not None:
            raw_p = match.group("pause")
            dots = raw_p.count(".")
            lbl = "Short pause" if dots == 1 else ("Medium pause" if dots == 2 else "Long pause")
            spans.append(TranscriptionSpan(kind="pause", text=raw_p, label=lbl))
        elif match.group("uncertain") is not None:
            raw_c = match.group("uncertain")
            inner = raw_c[1:-1]
            spans.append(
                TranscriptionSpan(
                    kind="uncertain",
                    text=inner,
                    label="Uncertain segment(s)",
                )
            )
        elif match.group("indet") is not None:
            ch = match.group("indet")
            spans.append(
                TranscriptionSpan(
                    kind="indeterminate",
                    text=ch,
                    label=INDETERMINATE_SYMBOLS.get(ch, "Indeterminate segment"),
                )
            )
        pos = match.end()
    if pos < len(text):
        tail = text[pos:]
        if tail.strip():
            spans.append(TranscriptionSpan(kind="segments", text=tail.strip()))
            segs.extend(_segment_plain(tail))
    return spans, segs


def parse_extipa_transcription(text: str) -> ParsedTranscription:
    """Parse VoQS spans and connected-speech uncertainty wrappers without polluting segment lists.

    Clean IPA segments inside plain text and VoQS span interiors are returned in
    ``clean_segments``; braces, parentheses, pauses, unintelligible stretches, and
    indeterminate placeholders (``◯``, ``Ⓒ``, ``Ⓥ``) are never emitted as segments.
    """
    spans: list[TranscriptionSpan] = []
    clean_segments: list[str] = []
    pos = 0
    for match in _VOQS_SPAN_RE.finditer(text):
        if match.start() > pos:
            pre_spans, pre_segs = _parse_inline_annotations(text[pos : match.start()])
            spans.extend(pre_spans)
            clean_segments.extend(pre_segs)
        open_code = match.group("open")
        close_code = match.group("close")
        body = match.group("body").strip()
        if open_code == close_code:
            base_code = open_code.rstrip("!123")
            label = VOQS_QUALITY_CODES.get(
                open_code,
                VOQS_QUALITY_CODES.get(base_code, f"VoQS {open_code}"),
            )
            spans.append(
                TranscriptionSpan(
                    kind="voqs",
                    text=body,
                    quality=open_code,
                    label=label,
                )
            )
            _, body_segs = _parse_inline_annotations(body)
            clean_segments.extend(body_segs)
        else:
            # Mismatched braces fall back to inline parsing without emitting braces as segments
            safe_inner = match.group(0).replace("{", " ").replace("}", " ")
            fb_spans, fb_segs = _parse_inline_annotations(safe_inner)
            spans.extend(fb_spans)
            clean_segments.extend(fb_segs)
        pos = match.end()
    if pos < len(text):
        tail_spans, tail_segs = _parse_inline_annotations(text[pos:])
        spans.extend(tail_spans)
        clean_segments.extend(tail_segs)
    return ParsedTranscription(raw=text, spans=spans, clean_segments=clean_segments)
