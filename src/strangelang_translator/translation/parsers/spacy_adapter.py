"""spaCy English Universal Dependencies parser adapter."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import TYPE_CHECKING

import spacy
from spacy.language import Language

from strangelang_translator.models.lexicon import UniversalPOS
from strangelang_translator.translation.parsers.base import RawUDParse, RawUDToken, register_parser

if TYPE_CHECKING:
    from strangelang_translator.runtime.lexicon_cache import LexicalMetadataResolver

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
    "ROOT": "root",
}


@lru_cache(maxsize=2)
def _load_spacy(model_name: str = "en_core_web_sm") -> Language:
    return spacy.load(model_name)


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
        model_name: str = "en_core_web_sm",
        lexical_resolver: LexicalMetadataResolver | None = None,
    ) -> None:
        self._nlp = _load_spacy(model_name)
        self._lexical_resolver = lexical_resolver
        self._lemma_indexes: dict[str, set[str]] = {}
        self._verb_lemmas: set[str] = set()
        if "lemmatizer" in self._nlp.pipe_names:
            lem = self._nlp.get_pipe("lemmatizer")
            for sp_key, upos_key in (("noun", "NOUN"), ("verb", "VERB"), ("adj", "ADJ"), ("adv", "ADV")):
                self._lemma_indexes[upos_key] = set(lem.lookups.get_table("lemma_index", {}).get(sp_key, ()))
            self._verb_lemmas = self._lemma_indexes.get("VERB", set())

    def parse(self, text: str) -> list[RawUDParse]:
        doc = self._nlp(_normalise_input_typography(text))
        parses: list[RawUDParse] = []
        for orig_sent in doc.sents:
            caps_fixed = _normalise_all_caps_sentence(orig_sent.text)
            if caps_fixed is not None:
                sub_doc = self._nlp(caps_fixed)
                sent = next(iter(sub_doc.sents), orig_sent)
            else:
                sent = orig_sent
            tok_list = [t for t in sent if t.pos_ != "PUNCT"]
            punct = "."
            for t in reversed(list(sent)):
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
                for mk in ("Number", "Person", "Tense", "VerbForm", "Aspect", "Voice", "Case", "Definite"):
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
                        and tok.ent_type_ in {"", "GPE"}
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
                    if lemma in {"you", "your", "yourself"}:
                        feats["Person"] = "2"
                        feats.pop("Number", None)
                        underspecified.append("Number")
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

            parses.append(
                RawUDParse(
                    tokens=raw_tokens,
                    raw_text=sent.text.strip(),
                    punctuation=punct,
                    sentence_type=sentence_type,
                )
            )
        return parses


register_parser("spacy", SpacyParserAdapter)
