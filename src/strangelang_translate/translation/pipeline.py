"""Unified bidirectional TranslationService supporting English <-> Conlang and Conlang <-> Conlang."""

from __future__ import annotations

import re
import threading
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.lexicon import Lexeme, LexicalRegister, UniversalPOS
from strangelang_translate.models.state import LanguageState
from strangelang_translate.runtime.domains import DomainResolver
from strangelang_translate.runtime.lexicon_cache import (
    LexicalMetadataResolver,
    PronunciationResolver,
    begin_kaikki_request_scope,
    end_kaikki_request_scope,
)
from strangelang_translate.runtime.oov_eval import ProbabilisticOOVRoute
from strangelang_translate.translation.analyser import ConlangAnalyser, ReverseIndex
from strangelang_translate.translation.disambiguation import (
    AmbiguityPrompt,
    DisambiguationTaggerProtocol,
    language_marks_definiteness,
)
from strangelang_translate.translation.generator import (
    ConlangGenerator,
    OOVBorrowingRecord,
    RenderedTokenEvent,
    TranslationOutput,
)
from strangelang_translate.translation.mwe import MWENormaliser
from strangelang_translate.translation.parsers import get_parser
from strangelang_translate.translation.parsers.base import RawUDParse
from strangelang_translate.translation.realiser import EnglishRealiser


def build_rate_limit_notice(limited_words: list[str], tiers: list[str] | None = None) -> str | None:
    if not limited_words:
        return None
    count = len(limited_words)
    noun = "word" if count == 1 else "words"
    tier_info = f" ({', '.join(tiers)})" if tiers else ""
    return (
        f"Live Wiktionary lookup reached a temporary rate cap{tier_info} for {count} {noun}; "
        f"fell back to the local offline dictionary — pronunciation or etymology precision may be slightly reduced."
    )


class DocumentTranslationResult(BaseModel):
    """Multi-sentence, paragraph-preserving translation output."""

    text: str = ""
    ipa: str = ""
    paragraphs: list[list[TranslationOutput]] = Field(default_factory=list)
    sentence_count: int = 0
    paragraph_count: int = 0
    oov_borrowings: list[str] = Field(default_factory=list)
    oov_records: list[OOVBorrowingRecord] = Field(default_factory=list)
    unresolved_prompts: list[AmbiguityPrompt] = Field(default_factory=list)
    applied_tags: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    rate_limit_notice: str | None = None
    rate_limited_words: list[str] = Field(default_factory=list)


def _split_paragraphs(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [
        re.sub(r"\s*\r?\n\s*", " ", p).strip()
        for p in re.split(r"\r?\n\s*\r?\n", cleaned)
        if p.strip()
    ]


def _split_conlang_sentences(paragraph: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paragraph.strip()) if s.strip()]
    return parts or ([paragraph.strip()] if paragraph.strip() else [])


class TranslationService:
    """Orchestrates parsing, analysis, disambiguation, and generation across a family."""

    def __init__(
        self,
        languages: dict[str, LanguageState],
        reverse_indexes: dict[str, ReverseIndex] | None = None,
        declarative_oov_chains: dict[str, list[str]] | None = None,
        oov_policies: dict[str, tuple[Literal["borrow", "flag", "synthesise"], str]] | None = None,
        oov_domain_donors: dict[str, dict[str, str]] | None = None,
        oov_probabilistic_routes: dict[str, list[ProbabilisticOOVRoute]] | None = None,
        extra_donors: dict[str, LanguageState] | None = None,
        internal_node_ids: list[str] | None = None,
        dataset_licence_policy: str = "allow_sharealike",
        domain_resolver: DomainResolver | None = None,
        pronunciation_resolver: PronunciationResolver | None = None,
        parser_name: str = "spacy",
        parser_model: str | None = None,
        trf_backend: str = "auto",
    ) -> None:
        self.languages = languages
        self.reverse_indexes = reverse_indexes or {
            nid: ReverseIndex.build(st) for nid, st in languages.items()
        }
        self.declarative_oov_chains = declarative_oov_chains or {}
        self.oov_policies = oov_policies or {}
        self.oov_domain_donors = oov_domain_donors or {}
        self.oov_probabilistic_routes = oov_probabilistic_routes or {}
        self.extra_donors = extra_donors or {}
        self.internal_node_ids = set(internal_node_ids or languages.keys())
        self.dataset_licence_policy = dataset_licence_policy
        self.domain_resolver = domain_resolver
        self.pronunciation_resolver = pronunciation_resolver or PronunciationResolver(
            licence_policy=dataset_licence_policy
        )
        self.lexical_resolver: LexicalMetadataResolver = self.pronunciation_resolver._meta_resolver
        if parser_name.lower() == "spacy":
            self._parser = get_parser(
                parser_name,
                model_name=parser_model,
                trf_backend=trf_backend,
            )
        else:
            self._parser = get_parser(parser_name)
        if hasattr(self._parser, "_lexical_resolver"):
            self._parser._lexical_resolver = self.lexical_resolver  # type: ignore[attr-defined]
        self._mwe = MWENormaliser()
        self._generator = ConlangGenerator()
        self._analyser = ConlangAnalyser()
        self._realiser = EnglishRealiser()
        self._oov_cache: dict[str, dict[str, Lexeme]] = {}
        self._lock = threading.RLock()

    def _require_tagger(self, tagger: DisambiguationTaggerProtocol | None) -> DisambiguationTaggerProtocol:
        if tagger is None:
            raise ValueError(
                "An explicit disambiguation tagger is required when disambiguation_mode='interactive'."
            )
        return tagger

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"] = "auto",
        manual_tags: dict[str, str] | None = None,
        confidence_threshold: float = 0.75,
        tagger: DisambiguationTaggerProtocol | None = None,
        register: LexicalRegister | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
        kaikki_rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
        allow_live_kaikki: bool | None = None,
        on_offline_stale_hit: Callable[[str, str], None] | None = None,
    ) -> TranslationOutput:
        src_key = source_lang.strip()
        dst_key = target_lang.strip()
        paragraphs = _split_paragraphs(text)
        if not paragraphs:
            return TranslationOutput(text="", ipa="")

        eff_live = (
            self.pronunciation_resolver.allow_live_kaikki
            if allow_live_kaikki is None
            else allow_live_kaikki
        )
        tok_scope, scope = begin_kaikki_request_scope(
            rate_limiter=kaikki_rate_limiter,
            allow_live_kaikki=eff_live,
            on_offline_stale_hit=on_offline_stale_hit,
        )
        try:
            if len(paragraphs) == 1:
                if src_key.lower() == "english":
                    parses = self._parser.parse(paragraphs[0])
                    if not parses:
                        return TranslationOutput(text="", ipa="")
                    if len(parses) == 1:
                        out = self._translate_english_parse(
                            parses[0],
                            dst_key,
                            disambiguation_mode=disambiguation_mode,
                            manual_tags=manual_tags,
                            tagger=tagger,
                            register=register,
                            on_token_rendered=on_token_rendered,
                        )
                        lim = list(scope["rate_limited_words"])
                        if lim:
                            out.rate_limited_words = lim
                            out.rate_limit_notice = build_rate_limit_notice(
                                lim, list(scope["rate_limit_tiers"])
                            )
                        return out
                else:
                    sents = _split_conlang_sentences(paragraphs[0])
                    if len(sents) <= 1:
                        out = self._translate_conlang_sentence(
                            sents[0] if sents else text,
                            src_key,
                            dst_key,
                            disambiguation_mode=disambiguation_mode,
                            manual_tags=manual_tags,
                            confidence_threshold=confidence_threshold,
                            tagger=tagger,
                            register=register,
                            on_token_rendered=on_token_rendered,
                        )
                        lim = list(scope["rate_limited_words"])
                        if lim:
                            out.rate_limited_words = lim
                            out.rate_limit_notice = build_rate_limit_notice(
                                lim, list(scope["rate_limit_tiers"])
                            )
                        return out

            doc = self.translate_document(
                text=text,
                source_lang=src_key,
                target_lang=dst_key,
                disambiguation_mode=disambiguation_mode,
                manual_tags=manual_tags,
                confidence_threshold=confidence_threshold,
                tagger=tagger,
                register=register,
                on_token_rendered=on_token_rendered,
                kaikki_rate_limiter=kaikki_rate_limiter,
                allow_live_kaikki=allow_live_kaikki,
                on_offline_stale_hit=on_offline_stale_hit,
            )
            status: Literal["complete", "needs_disambiguation"] = (
                "needs_disambiguation"
                if (doc.unresolved_prompts and disambiguation_mode == "prompt_payload")
                else "complete"
            )
            return TranslationOutput(
                status=status,
                text=doc.text,
                ipa=doc.ipa,
                unresolved_prompts=doc.unresolved_prompts,
                applied_tags=doc.applied_tags,
                oov_borrowings=doc.oov_borrowings,
                oov_records=doc.oov_records,
                warnings=doc.warnings,
                rate_limited_words=doc.rate_limited_words,
                rate_limit_notice=doc.rate_limit_notice,
            )
        finally:
            end_kaikki_request_scope(tok_scope)

    def translate_document(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"] = "auto",
        manual_tags: dict[str, str] | None = None,
        confidence_threshold: float = 0.75,
        tagger: DisambiguationTaggerProtocol | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        register: LexicalRegister | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
        kaikki_rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
        allow_live_kaikki: bool | None = None,
        on_sentence_complete: Callable[[int, TranslationOutput], None] | None = None,
        on_offline_stale_hit: Callable[[str, str], None] | None = None,
    ) -> DocumentTranslationResult:
        """Translate multi-sentence / multi-paragraph text while preserving paragraph breaks."""
        src_key = source_lang.strip()
        dst_key = target_lang.strip()
        raw_paragraphs = _split_paragraphs(text)
        if not raw_paragraphs:
            return DocumentTranslationResult()

        eff_live = (
            self.pronunciation_resolver.allow_live_kaikki
            if allow_live_kaikki is None
            else allow_live_kaikki
        )
        tok_scope, scope = begin_kaikki_request_scope(
            rate_limiter=kaikki_rate_limiter,
            allow_live_kaikki=eff_live,
            on_offline_stale_hit=on_offline_stale_hit,
        )
        try:
            segmented_en: list[list[RawUDParse]] = []
            segmented_con: list[list[str]] = []
            total_sentences = 0
            if src_key.lower() == "english":
                if hasattr(self._parser, "parse_paragraphs"):
                    batch_parses = self._parser.parse_paragraphs(raw_paragraphs)
                    for parses in batch_parses:
                        if parses:
                            segmented_en.append(parses)
                            total_sentences += len(parses)
                else:
                    for para in raw_paragraphs:
                        parses = self._parser.parse(para)
                        if parses:
                            segmented_en.append(parses)
                            total_sentences += len(parses)
            else:
                for para in raw_paragraphs:
                    sents = _split_conlang_sentences(para)
                    if sents:
                        segmented_con.append(sents)
                        total_sentences += len(sents)

            out_paragraphs: list[list[TranslationOutput]] = []
            para_texts: list[str] = []
            para_ipas: list[str] = []
            seen_oov_str: set[str] = set()
            oov_borrowings: list[str] = []
            seen_oov_rec: set[tuple[str, str]] = set()
            oov_records: list[OOVBorrowingRecord] = []
            all_prompts: list[AmbiguityPrompt] = []
            applied_tags: dict[str, str] = {}
            doc_warnings: list[str] = []

            done = 0
            global_sent_idx = 0

            para_iterable: list[list[Any]] = (
                segmented_en if src_key.lower() == "english" else segmented_con  # type: ignore[assignment]
            )
            for units in para_iterable:
                sent_outputs: list[TranslationOutput] = []
                for unit in units:
                    prefix = f"sent_{global_sent_idx}:"
                    scoped_tags: dict[str, str] = dict(manual_tags or {})
                    for k, v in (manual_tags or {}).items():
                        if k.startswith(prefix):
                            scoped_tags[k[len(prefix) :]] = v

                    if src_key.lower() == "english":
                        res = self._translate_english_parse(
                            unit,
                            dst_key,
                            disambiguation_mode=disambiguation_mode,
                            manual_tags=scoped_tags,
                            tagger=tagger,
                            register=register,
                            on_token_rendered=on_token_rendered,
                        )
                    else:
                        res = self._translate_conlang_sentence(
                            unit,
                            src_key,
                            dst_key,
                            disambiguation_mode=disambiguation_mode,
                            manual_tags=scoped_tags,
                            confidence_threshold=confidence_threshold,
                            tagger=tagger,
                            register=register,
                            on_token_rendered=on_token_rendered,
                        )
                    sent_outputs.append(res)
                    if on_sentence_complete is not None:
                        on_sentence_complete(global_sent_idx, res)

                    for ob in res.oov_borrowings:
                        if ob not in seen_oov_str:
                            seen_oov_str.add(ob)
                            oov_borrowings.append(ob)
                    for rec in res.oov_records:
                        key = (rec.donor_node_id, rec.concept_id)
                        if key not in seen_oov_rec:
                            seen_oov_rec.add(key)
                            oov_records.append(rec)
                    for pr in res.unresolved_prompts:
                        if total_sentences > 1:
                            all_prompts.append(pr.model_copy(update={"prompt_id": f"{prefix}{pr.prompt_id}"}))
                        else:
                            all_prompts.append(pr)
                    for tk, tv in res.applied_tags.items():
                        key = f"{prefix}{tk}" if total_sentences > 1 else tk
                        applied_tags[key] = tv
                    for w in res.warnings:
                        if w not in doc_warnings:
                            doc_warnings.append(w)

                    global_sent_idx += 1
                    done += 1
                    if progress_callback is not None:
                        progress_callback(done, total_sentences)

                out_paragraphs.append(sent_outputs)
                s_texts = [s.text for s in sent_outputs if s.text]
                s_ipas = [s.ipa.strip("/") for s in sent_outputs if s.ipa]
                if s_texts:
                    para_texts.append(" ".join(s_texts))
                if s_ipas:
                    para_ipas.append(" ".join(s_ipas))

            doc_ipa = "\n\n".join(f"/{ip}/" for ip in para_ipas) if para_ipas else ""
            lim = list(scope["rate_limited_words"])
            notice = build_rate_limit_notice(lim, list(scope["rate_limit_tiers"])) if lim else None
            return DocumentTranslationResult(
                text="\n\n".join(para_texts),
                ipa=doc_ipa,
                paragraphs=out_paragraphs,
                sentence_count=total_sentences,
                paragraph_count=len(out_paragraphs),
                oov_borrowings=oov_borrowings,
                oov_records=oov_records,
                unresolved_prompts=all_prompts,
                applied_tags=applied_tags,
                warnings=doc_warnings,
                rate_limited_words=lim,
                rate_limit_notice=notice,
            )
        finally:
            end_kaikki_request_scope(tok_scope)

    @staticmethod
    def _collect_custom_concepts(state: LanguageState) -> set[str]:
        custom_concepts, _ = TranslationService._collect_custom_concepts_and_forms(state)
        return custom_concepts

    @staticmethod
    def _collect_custom_concepts_and_forms(
        state: LanguageState,
    ) -> tuple[set[str], dict[tuple[str, ...], tuple[str, UniversalPOS, dict[str, str], bool]]]:
        custom_concepts: set[str] = set()
        custom_forms: dict[tuple[str, ...], tuple[str, UniversalPOS, dict[str, str], bool]] = {}

        def _words_tuple(text: str) -> tuple[str, ...]:
            return tuple(w.lower() for w in text.replace("_", " ").split() if w)

        for cid, ov in state.overrides.items():
            if ov.kind in {"concept_remap", "coinage"} and ov.target_lexeme_id:
                custom_concepts.add(cid)

        for lex in state.lexicon.values():
            has_hints = any(
                (lex.en_surface, lex.en_plural, lex.en_past, lex.en_participle)
            )
            is_custom_origin = any(
                e.change_summary == "coined" or e.change_summary.startswith("compound:")
                for e in lex.etymology
            )
            for cid in lex.concepts:
                if "|" not in cid:
                    continue
                lemma_part, pos_part = cid.split("|", 1)
                c_pos: UniversalPOS = pos_part.upper()  # type: ignore[assignment]
                has_upper = any(ch.isupper() for ch in lemma_part)
                if (
                    c_pos == "PROPN"
                    or " " in lemma_part
                    or "_" in lemma_part
                    or has_hints
                    or has_upper
                    or is_custom_origin
                ):
                    custom_concepts.add(cid)

                base_words = _words_tuple(lemma_part)
                surf_words = _words_tuple(lex.en_surface) if lex.en_surface else base_words
                if not base_words:
                    continue

                if lex.en_surface and surf_words:
                    custom_forms[surf_words] = (cid, c_pos, {}, False)
                if lex.en_plural and c_pos == "NOUN":
                    pl_words = _words_tuple(lex.en_plural)
                    if pl_words:
                        is_invar = pl_words == surf_words or pl_words == base_words
                        if is_invar:
                            custom_forms[pl_words] = (cid, "NOUN", {}, True)
                        else:
                            custom_forms[pl_words] = (cid, "NOUN", {"Number": "Plur"}, False)
                if lex.en_past and c_pos == "VERB":
                    past_words = _words_tuple(lex.en_past)
                    if past_words:
                        feats = (
                            {"Tense": "Past"}
                            if lex.en_past == lex.en_participle
                            else {"Tense": "Past", "VerbForm": "Fin"}
                        )
                        custom_forms[past_words] = (cid, "VERB", feats, False)
                if lex.en_participle and c_pos == "VERB" and lex.en_participle != lex.en_past:
                    part_words = _words_tuple(lex.en_participle)
                    if part_words:
                        custom_forms[part_words] = (
                            cid,
                            "VERB",
                            {"Tense": "Past", "VerbForm": "Part"},
                            False,
                        )

                if (has_hints or has_upper or is_custom_origin) and c_pos in {"NOUN", "VERB", "ADJ"}:
                    custom_forms.setdefault(base_words, (cid, c_pos, {}, False))
                    if (
                        c_pos == "NOUN"
                        and not (lex.en_plural and _words_tuple(lex.en_plural) in {surf_words, base_words})
                    ):
                        reg_pl = base_words[:-1] + (base_words[-1] + "s",)
                        custom_forms.setdefault(reg_pl, (cid, "NOUN", {"Number": "Plur"}, False))

        return custom_concepts, custom_forms

    def _translate_english_parse(
        self,
        parse: RawUDParse,
        dst_key: str,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"],
        manual_tags: dict[str, str] | None,
        tagger: DisambiguationTaggerProtocol | None,
        register: LexicalRegister | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
    ) -> TranslationOutput:
        target_state = self._get_lang(dst_key)
        custom_cids, custom_forms = self._collect_custom_concepts_and_forms(target_state)
        ir = self._mwe.normalise(
            parse,
            custom_concepts=custom_cids or None,
            custom_forms=custom_forms or None,
        )
        return self._run_target_generation(
            ir,
            target_state,
            dst_key,
            disambiguation_mode=disambiguation_mode,
            manual_tags=dict(manual_tags or {}),
            tagger=tagger,
            source_has_articles=True,
            register=register,
            on_token_rendered=on_token_rendered,
        )

    def _translate_conlang_sentence(
        self,
        text: str,
        src_key: str,
        dst_key: str,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"],
        manual_tags: dict[str, str] | None,
        confidence_threshold: float,
        tagger: DisambiguationTaggerProtocol | None,
        register: LexicalRegister | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
    ) -> TranslationOutput:
        tags = dict(manual_tags or {})
        source_state = self._get_lang(src_key)
        source_has_articles = any(language_marks_definiteness(source_state))
        rev_idx = self.reverse_indexes.get(src_key)
        analysis = self._analyser.analyse(
            text,
            source_state,
            reverse_index=rev_idx,
            manual_tags=tags,
            confidence_threshold=confidence_threshold,
            disambiguation_mode=disambiguation_mode,
        )

        if analysis.unresolved_prompts:
            if disambiguation_mode == "interactive":
                cli_tagger = self._require_tagger(tagger)
                tags = cli_tagger.collect_tags(analysis.unresolved_prompts, tags)
                analysis = self._analyser.analyse(
                    text,
                    source_state,
                    reverse_index=rev_idx,
                    manual_tags=tags,
                    confidence_threshold=confidence_threshold,
                    disambiguation_mode="auto",
                )
            elif disambiguation_mode == "prompt_payload":
                preview = (
                    self._realiser.realise(
                        analysis.ir,
                        source_state=source_state,
                        manual_tags=tags,
                        disambiguation_mode="auto",
                    )
                    if dst_key.lower() == "english"
                    else self._run_target_generation(
                        analysis.ir,
                        self._get_lang(dst_key),
                        dst_key,
                        disambiguation_mode="auto",
                        manual_tags=tags,
                        source_has_articles=source_has_articles,
                        register=register,
                    )
                )
                return TranslationOutput(
                    status="needs_disambiguation",
                    text=preview.text,
                    ipa=preview.ipa,
                    ir=analysis.ir,
                    unresolved_prompts=analysis.unresolved_prompts,
                    applied_tags=tags,
                )

        if dst_key.lower() == "english":
            first_mode: Literal["interactive", "prompt_payload", "auto"] = (
                "prompt_payload" if disambiguation_mode == "interactive" else disambiguation_mode
            )
            res = self._realiser.realise(
                analysis.ir,
                source_state=source_state,
                manual_tags=tags,
                disambiguation_mode=first_mode,
            )
            if res.unresolved_prompts and disambiguation_mode == "interactive":
                cli_tagger = self._require_tagger(tagger)
                tags = cli_tagger.collect_tags(res.unresolved_prompts, tags)
                res = self._realiser.realise(
                    analysis.ir,
                    source_state=source_state,
                    manual_tags=tags,
                    disambiguation_mode="auto",
                )
            if analysis.unresolved_prompts and disambiguation_mode == "auto":
                res.unresolved_prompts = analysis.unresolved_prompts + res.unresolved_prompts
            return res

        target_state = self._get_lang(dst_key)
        res = self._run_target_generation(
            analysis.ir,
            target_state,
            dst_key,
            disambiguation_mode=disambiguation_mode,
            manual_tags=tags,
            tagger=tagger,
            source_has_articles=source_has_articles,
            register=register,
            on_token_rendered=on_token_rendered,
        )
        if analysis.unresolved_prompts and disambiguation_mode == "auto":
            res.unresolved_prompts = analysis.unresolved_prompts + res.unresolved_prompts
        return res

    def _run_target_generation(
        self,
        ir: Any,
        target_state: LanguageState,
        dst_key: str,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"],
        manual_tags: dict[str, str],
        tagger: DisambiguationTaggerProtocol | None = None,
        source_has_articles: bool = False,
        register: LexicalRegister | None = None,
        on_token_rendered: Callable[[RenderedTokenEvent], None] | None = None,
    ) -> TranslationOutput:
        oov_mode, donor_id = self.oov_policies.get(dst_key, ("borrow", "proto"))
        donor_state = self.languages.get(donor_id) or self.extra_donors.get(donor_id)
        oov_chain = self.declarative_oov_chains.get(dst_key)
        with self._lock:
            cache_bucket = self._oov_cache.setdefault(dst_key, {})

        domain_donors: dict[str, tuple[str, LanguageState, bool]] = {}
        for dom, ref_id in self.oov_domain_donors.get(dst_key, {}).items():
            d_st = self.languages.get(ref_id) or self.extra_donors.get(ref_id)
            if d_st is not None:
                domain_donors[dom] = (ref_id, d_st, ref_id == donor_id)

        prob_routes = self.oov_probabilistic_routes.get(dst_key)
        route_donors = {**self.languages, **self.extra_donors}

        if disambiguation_mode == "interactive":
            preview_events: list[RenderedTokenEvent] = []
            first_pass = self._generator.generate(
                ir,
                target_state,
                oov_mode=oov_mode,
                donor_state=donor_state,
                declarative_oov_chain=oov_chain,
                manual_tags=manual_tags,
                disambiguation_mode="prompt_payload",
                source_has_articles=source_has_articles,
                register=register,
                domain_donors=domain_donors or None,
                domain_resolver=self.domain_resolver,
                probabilistic_routes=prob_routes,
                route_donors=route_donors,
                pronunciation_resolver=self.pronunciation_resolver,
                on_token_rendered=(preview_events.append if on_token_rendered is not None else None),
            )
            if not first_pass.unresolved_prompts:
                if on_token_rendered is not None:
                    for ev in preview_events:
                        on_token_rendered(ev)
                first_pass.status = "complete"
                with self._lock:
                    for cid in first_pass.oov_records:
                        cache_bucket.setdefault(
                            cid.concept_id,
                            Lexeme(
                                lexeme_id=f"oov_{cid.concept_id.split('|')[0]}",
                                ipa=list(cid.evolved_ipa),
                                pos=cid.pos,
                                concepts=[cid.concept_id],
                                register=cid.persist_register,
                            ),
                        )
                return first_pass
            cli_tagger = self._require_tagger(tagger)
            manual_tags = cli_tagger.collect_tags(first_pass.unresolved_prompts, manual_tags)
            with self._lock:
                return self._generator.generate(
                    ir,
                    target_state,
                    oov_mode=oov_mode,
                    donor_state=donor_state,
                    declarative_oov_chain=oov_chain,
                    manual_tags=manual_tags,
                    disambiguation_mode="auto",
                    oov_cache=cache_bucket,
                    source_has_articles=source_has_articles,
                    register=register,
                    domain_donors=domain_donors or None,
                    domain_resolver=self.domain_resolver,
                    probabilistic_routes=prob_routes,
                    route_donors=route_donors,
                    pronunciation_resolver=self.pronunciation_resolver,
                    on_token_rendered=on_token_rendered,
                )

        with self._lock:
            return self._generator.generate(
                ir,
                target_state,
                oov_mode=oov_mode,
                donor_state=donor_state,
                declarative_oov_chain=oov_chain,
                manual_tags=manual_tags,
                disambiguation_mode=disambiguation_mode,
                oov_cache=cache_bucket,
                source_has_articles=source_has_articles,
                register=register,
                domain_donors=domain_donors or None,
                domain_resolver=self.domain_resolver,
                probabilistic_routes=prob_routes,
                route_donors=route_donors,
                pronunciation_resolver=self.pronunciation_resolver,
                on_token_rendered=on_token_rendered,
            )

    def _get_lang(self, key: str) -> LanguageState:
        if key not in self.languages:
            raise KeyError(
                f"Unknown language '{key}'. Available: {sorted(self.languages.keys())}"
            )
        return self.languages[key]
