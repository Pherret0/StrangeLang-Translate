"""spaCy English Universal Dependencies parser adapter."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
import os
from pathlib import Path
import re
import threading
from typing import TYPE_CHECKING, Any

import spacy
from spacy.language import Language
from spacy.tokens import Token

from strangelang_translate.models.lexicon import UniversalPOS
from strangelang_translate.translation.parsers.base import RawUDParse, RawUDToken, register_parser
from strangelang_translate.translation.parsers.onnx_trf import accelerate_trf_with_onnx

if TYPE_CHECKING:
    from strangelang_translate.runtime.lexicon_cache import LexicalMetadataResolver

_SPACY_POS_MAP: dict[str, UniversalPOS] = {
    "NOUN": "NOUN",
    "VERB": "VERB",
    "ADJ": "ADJ",
    "ADV": "ADV",
    "PRON": "PRON",
    "DET": "DET",
    "ADP": "ADP",
    "AUX": "AUX",
    "CCONJ": "CCONJ",
    "SCONJ": "SCONJ",
    "PART": "PART",
    "NUM": "NUM",
    "PROPN": "PROPN",
    "INTJ": "INTJ",
}

_PROPER_ENTITY_TYPES: set[str] = {"PERSON", "GPE", "LOC", "ORG", "FAC"}

_PARTICLE_WORDS: frozenset[str] = frozenset(
    {
        "de",
        "del",
        "della",
        "la",
        "le",
        "du",
        "da",
        "di",
        "van",
        "von",
        "der",
        "den",
        "ter",
        "ten",
        "al",
        "el",
        "ibn",
        "bin",
        "af",
        "av",
        "zu",
        "zum",
        "zur",
    }
)

_DEP_NORMALIZE: dict[str, str] = {
    "dobj": "obj",
    "nsubjpass": "nsubj:pass",
    "auxpass": "aux:pass",
    "poss": "nmod:poss",
    "relcl": "acl:relcl",
    "ROOT": "root",
}


_DEFAULT_TRANSLATOR_MODEL_ORDER: tuple[str, ...] = (
    "en_core_web_md",
    "en_core_web_lg",
    "en_core_web_trf",
    "en_core_web_sm",
)

SPACY_PARSER_CATALOGUE: tuple[dict[str, Any], ...] = (
    {
        "id": "en_core_web_trf",
        "label": "Best Accuracy (en_core_web_trf)",
        "recommended_for_studio": True,
        "download_size_hint": "~700 MB",
        "summary": "Best overall grammar and context accuracy.",
        "caveat": (
            "For archaic or specialist vocabulary (such as nautical 'jib'), "
            "Fast & Balanced can occasionally recognise rare nouns better."
        ),
        "is_warning": False,
    },
    {
        "id": "en_core_web_lg",
        "label": "Large Vocabulary (en_core_web_lg)",
        "recommended_for_studio": False,
        "download_size_hint": "~425 MB",
        "summary": "Broader coverage of uncommon literary words.",
        "caveat": "Uses noticeably more memory with similar grammar accuracy to Fast & Balanced.",
        "is_warning": False,
    },
    {
        "id": "en_core_web_md",
        "label": "Fast & Balanced (en_core_web_md)",
        "recommended_for_studio": False,
        "download_size_hint": "~55 MB",
        "summary": "Faster and lighter; helpful for archaic or specialist vocabulary.",
        "caveat": "Less accurate on complex sentences and dialogue.",
        "is_warning": False,
    },
    {
        "id": "en_core_web_sm",
        "label": "Lightweight / Legacy (en_core_web_sm)",
        "recommended_for_studio": False,
        "download_size_hint": "~15 MB",
        "summary": "Smallest download for very low-memory machines.",
        "caveat": "Warning: May misread rare nouns, ambiguous words, and proper names.",
        "is_warning": True,
    },
)


def _activate_overlay_safe() -> None:
    try:
        from strangelang_translate.runtime.desktop_runtime import activate_parser_overlay

        activate_parser_overlay()
    except ImportError:
        return

_PIPELINE_CACHE_LOCK = threading.RLock()
_PIPELINE_CACHE: OrderedDict[tuple[str, str], tuple[Language, str, threading.RLock]] = OrderedDict()
_MAX_CACHED_PIPELINES = 2


def spacy_model_is_installed(model_name: str) -> bool:
    """Return True if *model_name* is available in the base environment or active overlay."""
    _activate_overlay_safe()
    return bool(spacy.util.is_package(model_name))


def list_spacy_parser_options() -> list[dict[str, Any]]:
    """Return catalogue metadata and installation status for all supported English spaCy models."""
    _activate_overlay_safe()
    out: list[dict[str, Any]] = []
    for entry in SPACY_PARSER_CATALOGUE:
        out.append({**entry, "installed": bool(spacy.util.is_package(entry["id"]))})
    return out


def resolve_default_spacy_model(
    preferred: str | None = None,
    *,
    fallback_order: tuple[str, ...] = _DEFAULT_TRANSLATOR_MODEL_ORDER,
) -> str:
    """Resolve explicit, env-configured, or first-installed spaCy English model name."""
    _activate_overlay_safe()
    explicit = (preferred or "").strip()
    if explicit:
        return explicit
    env_model = os.environ.get("STRANGELANG_SPACY_MODEL", "").strip()
    if env_model:
        return env_model
    for cand in fallback_order:
        if spacy.util.is_package(cand):
            return cand
    return fallback_order[0]


def peek_spacy_backend(model_name: str, trf_backend: str = "auto") -> str:
    """Return active or expected execution backend for *model_name* without blocking on model load."""
    norm_backend = (trf_backend or "auto").strip().lower()
    with _PIPELINE_CACHE_LOCK:
        cached = _PIPELINE_CACHE.get((model_name, norm_backend))
        if cached is not None:
            return cached[1]
    if "trf" not in model_name.lower():
        return "cpu"
    if norm_backend == "pytorch":
        return "pytorch"
    _activate_overlay_safe()
    try:
        import onnxruntime as ort
        from strangelang_translate.translation.parsers.onnx_trf import resolve_onnx_provider

        _ep, label = resolve_onnx_provider(norm_backend, list(ort.get_available_providers()))
        return label
    except ImportError:
        return "pytorch"


def _load_spacy_cached(
    model_name: str,
    trf_backend: str = "auto",
    onnx_cache_dir: Path | None = None,
) -> tuple[Language, str, threading.RLock]:
    _activate_overlay_safe()
    norm_backend = (trf_backend or "auto").strip().lower()
    key = (model_name, norm_backend)
    with _PIPELINE_CACHE_LOCK:
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            _PIPELINE_CACHE.move_to_end(key)
            return cached
        if not spacy.util.is_package(model_name):
            raise RuntimeError(
                f"spaCy model '{model_name}' is not installed. "
                f"Install it with: python -m spacy download {model_name}"
            )
        if "trf" in model_name.lower():
            try:
                from strangelang_translate.runtime.desktop_runtime import (
                    refresh_thinc_torch_compat,
                )

                refresh_thinc_torch_compat()
            except ImportError:
                pass
            for _mod in ("spacy_curated_transformers", "spacy_transformers"):
                try:
                    __import__(_mod)
                except ImportError:
                    pass
        nlp = spacy.load(model_name)
        if "transformer" in nlp.pipe_names:
            active_backend = accelerate_trf_with_onnx(
                nlp,
                model_name=model_name,
                backend=norm_backend,
                cache_dir=onnx_cache_dir,
            )
        else:
            active_backend = "cpu"
        entry = (nlp, active_backend, threading.RLock())
        _PIPELINE_CACHE[key] = entry
        while len(_PIPELINE_CACHE) > _MAX_CACHED_PIPELINES:
            _PIPELINE_CACHE.popitem(last=False)
        return entry


def _normalise_input_typography(text: str) -> str:
    """Normalise curly quotes, glued em/en-dashes, and typographic ligatures prior to UD parsing."""
    s = text.strip()
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u0153", "oe")
        .replace("\u0152", "Oe")
        .replace("\u00e6", "ae")
        .replace("\u00c6", "Ae")
    )
    s = re.sub(r"([\u2014\u2013]+)", r" \1 ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _normalise_all_caps_sentence(sent_text: str) -> str | None:
    """Convert an ALL-CAPS sentence to sentence case so spaCy does not tag every word PROPN."""
    words = re.findall(r"[A-Za-z]+", sent_text)
    if len(words) < 2:
        return None
    if not all(w.isupper() for w in words):
        return None
    seen_first = False

    def _repl(match: re.Match[str]) -> str:
        nonlocal seen_first
        w = match.group(0)
        if not seen_first:
            seen_first = True
            return "I" if w == "I" else w.capitalize()
        return "I" if w == "I" else w.lower()

    return re.sub(r"[A-Za-z]+", _repl, sent_text)


class SpacyParserAdapter:
    """Adapter wrapping spaCy's English dependency parser into RawUDParse."""

    def __init__(
        self,
        model_name: str | None = None,
        lexical_resolver: LexicalMetadataResolver | None = None,
        *,
        trf_backend: str = "auto",
        onnx_cache_dir: Path | None = None,
    ) -> None:
        resolved_name = resolve_default_spacy_model(model_name)
        nlp, active_backend, pipe_lock = _load_spacy_cached(
            resolved_name,
            trf_backend=trf_backend,
            onnx_cache_dir=onnx_cache_dir,
        )
        self._model_name = resolved_name
        self._active_backend = active_backend
        self._nlp = nlp
        self._pipe_lock = pipe_lock
        self._lexical_resolver = lexical_resolver
        self._lemma_indexes: dict[str, set[str]] = {}
        self._verb_lemmas: set[str] = set()
        if "lemmatizer" in self._nlp.pipe_names:
            lem = self._nlp.get_pipe("lemmatizer")
            for sp_key, upos_key in (("noun", "NOUN"), ("verb", "VERB"), ("adj", "ADJ"), ("adv", "ADV")):
                self._lemma_indexes[upos_key] = set(lem.lookups.get_table("lemma_index", {}).get(sp_key, ()))
            self._verb_lemmas = self._lemma_indexes.get("VERB", set())

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def parse(self, text: str) -> list[RawUDParse]:
        norm_text = _normalise_input_typography(text)
        if not norm_text:
            return []
        with self._pipe_lock:
            doc = self._nlp(norm_text)
        parses: list[RawUDParse] = []
        for orig_sent in doc.sents:
            caps_fixed = _normalise_all_caps_sentence(orig_sent.text)
            if caps_fixed is not None:
                with self._pipe_lock:
                    sub_doc = self._nlp(caps_fixed)
                sent = next(iter(sub_doc.sents), orig_sent)
            else:
                sent = orig_sent
            sent_toks = [t for t in sent if not t.is_space]
            parsed = self._extract_parse_from_tokens(sent_toks, sent.text.strip())
            if parsed is not None:
                parses.append(parsed)
        return parses

    def parse_paragraphs(self, paragraphs: list[str]) -> list[list[RawUDParse]]:
        """Parse multiple paragraphs in packed whole-document chunks while preserving paragraph grouping."""
        if not paragraphs:
            return []
        norm_paras = [_normalise_input_typography(p) for p in paragraphs]
        non_empty = [(idx, p) for idx, p in enumerate(norm_paras) if p]
        if not non_empty:
            return [[] for _ in paragraphs]
        if len(non_empty) == 1:
            out_single: list[list[RawUDParse]] = [[] for _ in paragraphs]
            only_idx, _only_text = non_empty[0]
            out_single[only_idx] = self.parse(paragraphs[only_idx])
            return out_single

        out: list[list[RawUDParse]] = [[] for _ in paragraphs]
        max_chunk_chars = 50_000
        cur_batch: list[tuple[int, str]] = []
        cur_chars = 0
        chunks: list[list[tuple[int, str]]] = []
        for item in non_empty:
            add_len = len(item[1]) + (2 if cur_batch else 0)
            if cur_batch and (cur_chars + add_len) > max_chunk_chars:
                chunks.append(cur_batch)
                cur_batch = [item]
                cur_chars = len(item[1])
            else:
                cur_batch.append(item)
                cur_chars += add_len
        if cur_batch:
            chunks.append(cur_batch)

        for chunk in chunks:
            parts: list[str] = []
            spans: list[tuple[int, int, int]] = []
            starts: list[int] = []
            cursor = 0
            for p_idx, p_text in chunk:
                if parts:
                    parts.append("\n\n")
                    cursor += 2
                s_pos = cursor
                e_pos = cursor + len(p_text)
                parts.append(p_text)
                spans.append((p_idx, s_pos, e_pos))
                starts.append(s_pos)
                cursor = e_pos

            chunk_text = "".join(parts)
            with self._pipe_lock:
                doc = self._nlp(chunk_text)

            for orig_sent in doc.sents:
                tok_buckets: dict[int, list[Token]] = {}
                bucket_order: list[int] = []
                for tok in orig_sent:
                    if tok.is_space:
                        continue
                    slot = max(0, bisect_right(starts, tok.idx) - 1)
                    p_idx = spans[slot][0]
                    if p_idx not in tok_buckets:
                        tok_buckets[p_idx] = []
                        bucket_order.append(p_idx)
                    tok_buckets[p_idx].append(tok)

                if not bucket_order:
                    continue
                if len(bucket_order) == 1:
                    p_idx = bucket_order[0]
                    sent_text = orig_sent.text.strip()
                    caps_fixed = _normalise_all_caps_sentence(sent_text)
                    if caps_fixed is not None:
                        with self._pipe_lock:
                            sub_doc = self._nlp(caps_fixed)
                        sub_sent = next(iter(sub_doc.sents), orig_sent)
                        parsed = self._extract_parse_from_tokens(
                            [t for t in sub_sent if not t.is_space],
                            sub_sent.text.strip(),
                        )
                    else:
                        parsed = self._extract_parse_from_tokens(tok_buckets[p_idx], sent_text)
                    if parsed is not None:
                        out[p_idx].append(parsed)
                    continue

                # Sentence spanned across '\n\n': split per paragraph cleanly
                for p_idx in bucket_order:
                    sub_toks = tok_buckets[p_idx]
                    sub_start = sub_toks[0].idx
                    sub_end = sub_toks[-1].idx + len(sub_toks[-1].text)
                    sub_text = chunk_text[sub_start:sub_end].strip()
                    caps_fixed = _normalise_all_caps_sentence(sub_text)
                    if caps_fixed is not None:
                        with self._pipe_lock:
                            sub_doc = self._nlp(caps_fixed)
                        sub_sent = next(iter(sub_doc.sents), None)
                        if sub_sent is not None:
                            parsed = self._extract_parse_from_tokens(
                                [t for t in sub_sent if not t.is_space],
                                sub_sent.text.strip(),
                            )
                            if parsed is not None:
                                out[p_idx].append(parsed)
                            continue
                    parsed = self._extract_parse_from_tokens(sub_toks, sub_text)
                    if parsed is not None:
                        out[p_idx].append(parsed)
        return out

    def _extract_parse_from_tokens(self, sent_tokens: list[Token], raw_text: str) -> RawUDParse | None:
        tok_list = [t for t in sent_tokens if t.pos_ != "PUNCT" and not t.is_space]
        if not tok_list:
            return None
        punct = "."
        for t in reversed(sent_tokens):
            if t.pos_ == "PUNCT" and t.text in {".", "?", "!"}:
                punct = t.text
                break
        sentence_type = "interrogative" if punct == "?" else "declarative"
        idx_map = {t.i: idx for idx, t in enumerate(tok_list)}

        raw_tokens: list[RawUDToken] = []
        for idx, tok in enumerate(tok_list):
            is_mid_cap_nns = (
                idx > 0
                and not tok.is_sent_start
                and tok.tag_ == "NNS"
                and tok.text[:1].isupper()
                and tok.text[1:].islower()
                and not tok_list[idx - 1].text[:1].isupper()
            )
            is_elided_propn = bool(re.match(r"^[a-z]{1,2}'[A-Z]", tok.text))
            promoted_propn = is_elided_propn or (
                tok.pos_ == "NOUN"
                and (
                    tok.tag_ in {"NNP", "NNPS"}
                    or (tok.text[:1].isupper() and tok.ent_type_ in _PROPER_ENTITY_TYPES)
                    or is_mid_cap_nns
                )
            )
            if promoted_propn:
                upos: UniversalPOS = "PROPN"
            else:
                upos = _SPACY_POS_MAP.get(tok.pos_, "PART")
            morph = tok.morph.to_dict()
            feats: dict[str, str] = {}
            for mk in (
                "Number",
                "Person",
                "Tense",
                "VerbForm",
                "Aspect",
                "Voice",
                "Case",
                "Definite",
                "Mood",
                "Degree",
                "Polarity",
                "PronType",
                "NumType",
                "Reflex",
                "Poss",
            ):
                if mk in morph:
                    val = morph[mk]
                    if mk == "Definite":
                        feats["Definiteness"] = val
                    else:
                        feats[mk] = val
            if promoted_propn and tok.tag_ != "NNPS":
                feats.pop("Number", None)

            underspecified: list[str] = []
            lemma = tok.lemma_.lower()
            if tok.text == "&" and upos == "CCONJ":
                lemma = "and"
            low_text = tok.text.lower()

            # Rescue mis-tagged rare lowercase words and sentence-initial plural/known common NOUNs from PROPN
            if upos == "PROPN" and tok.ent_type_ not in {"PERSON", "ORG"} and tok.text.isalpha() and len(tok.text) >= 2:
                is_nobiliary = low_text in _PARTICLE_WORDS and (
                    (idx > 0 and tok_list[idx - 1].text[:1].isupper() and tok_list[idx - 1].pos_ == "PROPN")
                    or (idx + 1 < len(tok_list) and tok_list[idx + 1].text[:1].isupper() and tok_list[idx + 1].pos_ == "PROPN")
                )
                if not is_nobiliary and tok.text.islower() and tok.ent_type_ == "":
                    adj_idx = self._lemma_indexes.get("ADJ", set())
                    if tok.dep_ == "amod" or (tok.dep_ == "acomp" and low_text in adj_idx):
                        upos = "ADJ"
                        lemma = low_text
                    elif tok.dep_ == "advmod" and low_text.endswith("ly"):
                        upos = "ADV"
                        lemma = low_text
                    elif tok.dep_ in {"root", "ccomp", "xcomp", "advcl"} and (
                        low_text in self._verb_lemmas or lemma in self._verb_lemmas
                    ):
                        upos = "VERB"
                        lemma = low_text if low_text in self._verb_lemmas else lemma
                    elif self._lexical_resolver is not None:
                        new_u, new_l = self._lexical_resolver.verify_uncertain_token(
                            low_text, lemma, "NOUN", "NN", self._lemma_indexes.get("NOUN", set())
                        )
                        upos = new_u  # type: ignore[assignment]
                        lemma = new_l
                    else:
                        upos = "NOUN"
                        lemma = low_text
                elif (
                    idx == 0
                    and tok.text[:1].isupper()
                    and tok.text[1:].islower()
                    and tok.ent_type_ == ""
                ):
                    noun_idx = self._lemma_indexes.get("NOUN", set())
                    try:
                        import lemminflect

                        sing_cands = lemminflect.getLemma(low_text, upos="NOUN")
                        sing_l = sing_cands[0].lower() if sing_cands else low_text
                    except ImportError:
                        sing_l = low_text
                    if (sing_l != low_text and sing_l in noun_idx) or (
                        tok.ent_type_ == "" and low_text in noun_idx
                    ):
                        upos = "NOUN"
                        lemma = sing_l
                        if tok.tag_ in {"NNPS", "NNS"} or sing_l != low_text:
                            feats["Number"] = "Plur"

            # Fallback verb tense from Penn tag when morph omits Tense
            if upos == "VERB" and "Tense" not in feats:
                if tok.tag_ in {"VBD"}:
                    feats["Tense"] = "Past"
                elif tok.tag_ in {"VBZ", "VBP"}:
                    feats["Tense"] = "Pres"

            # Fix English silent-e verb lemmatisation errors ('shines' -> 'shin' instead of 'shine')
            if (
                upos == "VERB"
                and low_text.endswith("es")
                and len(low_text) >= 4
                and not low_text.endswith(("ches", "shes", "sses", "xes", "zes", "oes"))
                and f"{lemma}e" in self._verb_lemmas
            ):
                try:
                    import lemminflect

                    v_lems = lemminflect.getLemma(low_text, upos="VERB")
                    if f"{lemma}e" in {v.lower() for v in v_lems}:
                        lemma = f"{lemma}e"
                except ImportError:
                    lemma = f"{lemma}e"
            # Uncertainty-triggered lexical verification (Tier-1 permissive + Tier-2 Kaikki)
            if self._lexical_resolver is not None and low_text.isalpha() and upos in {"NOUN", "VERB", "ADJ", "ADV"}:
                known_set = self._lemma_indexes.get(upos, set())
                is_rule_guess = lemma != low_text and bool(known_set) and lemma not in known_set
                is_uninflected_oov = (
                    lemma == low_text
                    and bool(known_set)
                    and low_text not in known_set
                    and tok.tag_ in {"NNS", "VBD", "VBN", "VBG", "JJR", "JJS"}
                )
                if is_rule_guess or is_uninflected_oov:
                    new_upos, new_lemma = self._lexical_resolver.verify_uncertain_token(
                        low_text, lemma, upos, tok.tag_, known_set
                    )
                    if new_upos != upos:
                        upos = new_upos  # type: ignore[assignment]
                        if upos == "ADJ":
                            feats.pop("VerbForm", None)
                            feats.pop("Tense", None)
                            feats.pop("Aspect", None)
                    lemma = new_lemma

            # Offline rule fallback: repair spaCy rule-lemmatiser fabricating non-word verb lemmas
            # on un-*-ing participial adjectives (e.g. 'unprepossessing' -> 'unprepossesse').
            if (
                upos == "VERB"
                and tok.tag_ == "VBG"
                and low_text.startswith("un")
                and low_text.endswith("ing")
                and len(low_text) >= 6
                and self._verb_lemmas
                and lemma not in self._verb_lemmas
                and low_text[:-3] not in self._verb_lemmas
            ):
                upos = "ADJ"
                lemma = low_text
                feats.pop("VerbForm", None)
                feats.pop("Tense", None)
                feats.pop("Aspect", None)
            elif (
                upos == "VERB"
                and tok.tag_ == "VBG"
                and low_text.endswith("ssing")
                and lemma.endswith("sse")
                and self._verb_lemmas
                and lemma not in self._verb_lemmas
            ):
                lemma = low_text[:-3]
            if upos == "PRON":
                if lemma in {"you", "your"}:
                    feats["Person"] = "2"
                    feats.pop("Number", None)
                    underspecified.append("Number")
                elif low_text == "myself" or lemma == "myself":
                    feats["Person"] = "1"
                    feats["Number"] = "Sing"
                    feats["Reflex"] = "Yes"
                elif low_text == "yourself" or lemma == "yourself":
                    feats["Person"] = "2"
                    feats["Number"] = "Sing"
                    feats["Reflex"] = "Yes"
                    underspecified = [u for u in underspecified if u != "Number"]
                elif low_text == "himself" or lemma == "himself":
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Masc"
                    feats["Reflex"] = "Yes"
                elif low_text == "herself" or lemma == "herself":
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Fem"
                    feats["Reflex"] = "Yes"
                elif low_text == "itself" or lemma == "itself":
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Neut"
                    feats["Reflex"] = "Yes"
                elif low_text == "ourselves" or lemma == "ourselves":
                    feats["Person"] = "1"
                    feats["Number"] = "Plur"
                    feats["Reflex"] = "Yes"
                    if "Clusivity" not in underspecified:
                        underspecified.append("Clusivity")
                elif low_text == "yourselves" or lemma == "yourselves":
                    feats["Person"] = "2"
                    feats["Number"] = "Plur"
                    feats["Reflex"] = "Yes"
                elif low_text == "themselves" or lemma == "themselves":
                    feats["Person"] = "3"
                    feats["Number"] = "Plur"
                    feats["Reflex"] = "Yes"
                elif lemma in {"we", "us", "our"}:
                    feats["Person"] = "1"
                    feats["Number"] = "Plur"
                    underspecified.append("Clusivity")
                elif lemma in {"i", "me", "my"}:
                    feats["Person"] = "1"
                    feats["Number"] = "Sing"
                elif lemma in {"he", "him", "his"}:
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Masc"
                elif lemma in {"she", "her", "hers"}:
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Fem"
                elif lemma in {"it", "its"}:
                    feats["Person"] = "3"
                    feats["Number"] = "Sing"
                    feats["Gender"] = "Neut"
                elif lemma in {"they", "them", "their"}:
                    feats["Person"] = "3"
                    feats["Number"] = "Plur"

            head_id = -1 if tok.head.i == tok.i else idx_map.get(tok.head.i, -1)
            dep_rel = _DEP_NORMALIZE.get(tok.dep_, tok.dep_)
            raw_tokens.append(
                RawUDToken(
                    token_id=idx,
                    text=tok.text,
                    lemma=lemma,
                    upos=upos,
                    head_id=head_id,
                    dep_rel=dep_rel,
                    features=feats,
                    underspecified_features=underspecified,
                )
            )

        return RawUDParse(
            tokens=raw_tokens,
            raw_text=raw_text,
            punctuation=punct,
            sentence_type=sentence_type,
        )


register_parser("spacy", SpacyParserAdapter)
