"""Bidirectional NLP translation runtime (English <-> Conlang and Conlang <-> Conlang)."""

from strangelang_translate.translation.analyser import (
    AnalysisResult,
    CandidateReading,
    ConlangAnalyser,
    ReverseIndex,
)
from strangelang_translate.translation.disambiguation import (
    AmbiguityKind,
    AmbiguityOption,
    AmbiguityPrompt,
    AsymmetryDetector,
    DisambiguationTaggerProtocol,
    apply_manual_tags_to_ir,
    language_marks_definiteness,
)
from strangelang_translate.translation.generator import (
    ConlangGenerator,
    OOVBorrowingRecord,
    RenderedTokenEvent,
    TranslationOutput,
)
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.mwe import MWENormaliser
from strangelang_translate.translation.pipeline import (
    DocumentTranslationResult,
    TranslationService,
    build_rate_limit_notice,
)
from strangelang_translate.translation.realiser import EnglishRealiser

__all__ = [
    "AmbiguityKind",
    "AmbiguityOption",
    "AmbiguityPrompt",
    "AnalysisResult",
    "AsymmetryDetector",
    "CandidateReading",
    "ConlangAnalyser",
    "ConlangGenerator",
    "DisambiguationTaggerProtocol",
    "DocumentTranslationResult",
    "EnglishRealiser",
    "MWENormaliser",
    "OOVBorrowingRecord",
    "RenderedTokenEvent",
    "ReverseIndex",
    "SentenceIR",
    "TokenIR",
    "TranslationOutput",
    "TranslationService",
    "apply_manual_tags_to_ir",
    "build_rate_limit_notice",
    "language_marks_definiteness",
]
