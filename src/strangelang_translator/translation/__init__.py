"""Bidirectional NLP translation runtime (English <-> Conlang and Conlang <-> Conlang)."""

from strangelang_translator.translation.analyser import (
    AnalysisResult,
    CandidateReading,
    ConlangAnalyser,
    ReverseIndex,
)
from strangelang_translator.translation.disambiguation import (
    AmbiguityKind,
    AmbiguityOption,
    AmbiguityPrompt,
    AsymmetryDetector,
    DisambiguationTaggerProtocol,
    apply_manual_tags_to_ir,
    language_marks_definiteness,
)
from strangelang_translator.translation.generator import (
    ConlangGenerator,
    OOVBorrowingRecord,
    RenderedTokenEvent,
    TranslationOutput,
)
from strangelang_translator.translation.ir import SentenceIR, TokenIR
from strangelang_translator.translation.mwe import MWENormaliser
from strangelang_translator.translation.pipeline import (
    DocumentTranslationResult,
    TranslationService,
    build_rate_limit_notice,
)
from strangelang_translator.translation.realiser import EnglishRealiser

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
