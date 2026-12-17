"""English surface realiser: SentenceIR -> Natural British English prose via lemminflect."""

from __future__ import annotations

from typing import Literal

from lemminflect import getInflection

from strangelang_translator.models.lexicon import Lexeme
from strangelang_translator.models.state import LanguageState
from strangelang_translator.translation.disambiguation import AsymmetryDetector, apply_manual_tags_to_ir
from strangelang_translator.translation.generator import TranslationOutput
from strangelang_translator.translation.ir import SentenceIR, TokenIR

_IRREGULAR_PAST: dict[str, str] = {
    "see": "saw",
    "give": "gave",
    "run": "ran",
    "go": "went",
    "come": "came",
    "have": "had",
    "hold": "held",
    "take": "took",
    "make": "made",
    "do": "did",
    "say": "said",
    "speak": "spoke",
    "tell": "told",
    "hear": "heard",
    "know": "knew",
    "understand": "understood",
    "think": "thought",
    "eat": "ate",
    "drink": "drank",
    "sleep": "slept",
    "write": "wrote",
    "read": "read",
    "find": "found",
    "lose": "lost",
    "stand": "stood",
    "sit": "sat",
    "bring": "brought",
    "send": "sent",
    "build": "built",
    "leave": "left",
    "buy": "bought",
    "be": "was",
}

_IRREGULAR_PARTICIPLE: dict[str, str] = {
    "see": "seen",
    "give": "given",
    "run": "run",
    "go": "gone",
    "have": "had",
    "take": "taken",
    "make": "made",
    "do": "done",
    "know": "known",
    "write": "written",
    "eat": "eaten",
    "drink": "drunk",
    "be": "been",
}

_PRONOUN_SURFACES: dict[tuple[str, str], str] = {
    ("i|PRON", "Nom"): "I",
    ("i|PRON", "Acc"): "me",
    ("i|PRON", "Gen"): "my",
    ("you|PRON", "Nom"): "you",
    ("you|PRON", "Acc"): "you",
    ("you|PRON", "Gen"): "your",
    ("he|PRON", "Nom"): "he",
    ("he|PRON", "Acc"): "him",
    ("he|PRON", "Gen"): "his",
    ("she|PRON", "Nom"): "she",
    ("she|PRON", "Acc"): "her",
    ("she|PRON", "Gen"): "her",
    ("it|PRON", "Nom"): "it",
    ("it|PRON", "Acc"): "it",
    ("it|PRON", "Gen"): "its",
    ("we|PRON", "Nom"): "we",
    ("we|PRON", "Acc"): "us",
    ("we|PRON", "Gen"): "our",
    ("they|PRON", "Nom"): "they",
    ("they|PRON", "Acc"): "them",
    ("they|PRON", "Gen"): "their",
}

_ROLE_PREP: dict[str, str] = {
    "Recipient": "to",
    "Location": "in",
    "Source": "from",
    "Instrument": "with",
    "Possessor": "of",
}


def _inflect_uk(lemma: str, tag: str, fallback_suffix: str) -> str:
    """Inflect an English word while preserving British English stems."""
    inf = getInflection(lemma, tag=tag)
    if inf:
        return inf[0]
    if lemma.endswith("ise"):
        if tag == "VBZ":
            return lemma + "s"
        if tag in {"VBD", "VBN"}:
            return lemma + "d"
    return lemma + fallback_suffix


def _pluralise_english_surface(surface: str) -> str:
    """Pluralise the head word of an English noun surface, preserving capitalisation."""
    parts = surface.split()
    if not parts:
        return surface
    last = parts[-1]
    inf = _inflect_uk(last.lower(), "NNS", "s")
    if last and last[0].isupper() and inf:
        inf = inf[0].upper() + inf[1:]
    parts[-1] = inf
    return " ".join(parts)


def _lookup_hint_lexeme(tok: TokenIR, source_state: LanguageState | None) -> Lexeme | None:
    """Resolve source lexeme when English reverse-realisation hints may be present."""
    if source_state is None:
        return None
    if tok.forced_lexeme_id and tok.forced_lexeme_id in source_state.lexicon:
        return source_state.lexicon[tok.forced_lexeme_id]
    cands = source_state.find_lexemes_by_concept(tok.concept_id, pos=tok.pos)
    if not cands:
        cands = source_state.find_lexemes_by_concept(tok.concept_id)
    if not cands:
        return None
    for cand in cands:
        if cand.en_surface or cand.en_plural or cand.en_past or cand.en_participle:
            return cand
    return cands[0]


class EnglishRealiser:
    """Realises an abstract SentenceIR into grammatical British English prose."""

    def realise(
        self,
        ir: SentenceIR,
        source_state: LanguageState | None = None,
        manual_tags: dict[str, str] | None = None,
        disambiguation_mode: Literal["interactive", "prompt_payload", "auto"] = "auto",
    ) -> TranslationOutput:
        tags = manual_tags or {}
        all_prompts = (
            AsymmetryDetector.detect_for_english(ir, source_state)
            if source_state is not None
            else []
        )
        unresolved = [p for p in all_prompts if p.prompt_id not in tags]
        if unresolved and disambiguation_mode == "prompt_payload":
            preview_ir, _ = apply_manual_tags_to_ir(ir, all_prompts, tags, auto_fallback=True)
            text = self._render_english(preview_ir, source_state=source_state)
            return TranslationOutput(
                status="needs_disambiguation",
                text=text,
                ir=preview_ir,
                unresolved_prompts=unresolved,
                applied_tags=dict(tags),
            )

        resolved_ir, applied = apply_manual_tags_to_ir(
            ir, all_prompts, tags, auto_fallback=(disambiguation_mode == "auto" or bool(tags))
        )
        text = self._render_english(resolved_ir, source_state=source_state)
        return TranslationOutput(
            status="complete",
            text=text,
            ir=resolved_ir,
            unresolved_prompts=unresolved if disambiguation_mode == "auto" else [],
            applied_tags={**tags, **applied},
        )

    def _render_english(self, ir: SentenceIR, source_state: LanguageState | None = None) -> str:
        root = ir.by_id(ir.root_id)
        if root is None:
            return ""

        subj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel in {"nsubj", "nsubj:pass"}),
            None,
        )
        obj = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel == "obj"),
            None,
        )
        obls = [
            t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel in {"iobj", "obl"}
        ]
        advs = [t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel == "advmod"]

        modal_aux = next(
            (t for t in ir.tokens if t.head_id == root.token_id and t.dep_rel == "aux" and t.pos == "AUX"),
            None,
        )

        words: list[str] = []
        if subj is not None:
            words.extend(self._realise_np(ir, subj, is_subject=True, source_state=source_state))

        words.extend(self._realise_verb_phrase(root, subj, modal_aux=modal_aux, source_state=source_state))

        if obj is not None:
            words.extend(self._realise_np(ir, obj, is_subject=False, source_state=source_state))

        for obl in obls:
            prep = _ROLE_PREP.get(obl.semantic_role or "", "in")
            words.append(prep)
            words.extend(self._realise_np(ir, obl, is_subject=False, source_state=source_state))

        for adv in advs:
            adv_lex = _lookup_hint_lexeme(adv, source_state)
            words.append(
                adv_lex.en_surface
                if (adv_lex and adv_lex.en_surface)
                else adv.concept_id.split("|")[0].replace("_", " ")
            )

        if not words:
            return ""
        text = " ".join(words)
        text = text[0].upper() + text[1:] + ir.punctuation
        return text

    def _realise_np(
        self,
        ir: SentenceIR,
        tok: TokenIR,
        is_subject: bool,
        source_state: LanguageState | None = None,
    ) -> list[str]:
        if tok.pos == "PRON":
            case = "Nom" if is_subject else "Acc"
            pron_w = _PRONOUN_SURFACES.get((tok.concept_id, case))
            if pron_w:
                return [pron_w]

        lemma = tok.concept_id.split("|")[0].replace("_", " ")
        src_lex = _lookup_hint_lexeme(tok, source_state)
        base_surface = src_lex.en_surface if (src_lex and src_lex.en_surface) else lemma
        num = tok.features.get("Number", "Sing")
        if tok.pos == "NOUN" and num == "Plur":
            if src_lex and src_lex.en_plural:
                noun_word = src_lex.en_plural
            else:
                noun_word = _pluralise_english_surface(base_surface)
        else:
            noun_word = base_surface

        mods = [c for c in ir.children_of(tok.token_id) if c.dep_rel == "amod"]
        adj_words: list[str] = []
        for m in mods:
            m_lex = _lookup_hint_lexeme(m, source_state)
            adj_words.append(
                m_lex.en_surface
                if (m_lex and m_lex.en_surface)
                else m.concept_id.split("|")[0].replace("_", " ")
            )
        poss = [c for c in ir.children_of(tok.token_id) if c.dep_rel == "nmod:poss"]
        dets = [c for c in ir.children_of(tok.token_id) if c.dep_rel == "det"]

        np_core = adj_words + [noun_word]
        pron_poss_words: list[str] = []
        nom_poss_words: list[str] = []
        for p in poss:
            if p.pos == "PRON":
                pw = _PRONOUN_SURFACES.get((p.concept_id, "Gen"), p.concept_id.split("|")[0])
                pron_poss_words.append(pw)
            else:
                nom_poss_words.extend(["of"] + self._realise_np(ir, p, is_subject=False, source_state=source_state))

        det_words = [d.concept_id.split("|")[0].replace("_", " ") for d in dets if d.concept_id not in {"the|DET", "a|DET"}]

        if pron_poss_words:
            np_core = pron_poss_words + np_core
        elif det_words:
            np_core = det_words + np_core
        elif tok.pos == "NOUN":
            def_val = tok.features.get("Definiteness")
            if def_val == "Def":
                np_core = ["the"] + np_core
            elif def_val == "Ind" and num == "Sing":
                art = "an" if np_core[0][0].lower() in {"a", "e", "i", "o", "u"} else "a"
                np_core = [art] + np_core
            elif def_val is None and num == "Sing":
                np_core = ["the"] + np_core

        if nom_poss_words:
            np_core = np_core + nom_poss_words
        return np_core

    def _realise_verb_phrase(
        self,
        verb: TokenIR,
        subj: TokenIR | None,
        modal_aux: TokenIR | None = None,
        source_state: LanguageState | None = None,
    ) -> list[str]:
        raw_concept = verb.concept_id.split("|")[0]
        src_lex = _lookup_hint_lexeme(verb, source_state)
        if src_lex and src_lex.en_surface:
            parts = src_lex.en_surface.split()
        else:
            parts = raw_concept.split("_")
        head_lemma = parts[0]
        particle = " ".join(parts[1:]) if len(parts) > 1 else ""

        tense = verb.features.get("Tense", "Pres")
        aspect = verb.features.get("Aspect", "")
        voice = verb.features.get("Voice", "")
        neg = verb.features.get("Polarity") == "Neg"

        person = verb.features.get("Person") or (subj.features.get("Person") if subj else "3")
        number = verb.features.get("Number") or (subj.features.get("Number") if subj else "Sing")
        is_3sg = person == "3" and number == "Sing"

        out: list[str] = []
        if modal_aux is not None:
            modal_word = modal_aux.concept_id.split("|")[0].replace("_", " ")
            out.append(modal_word)
            if neg:
                out.append("not")
            if voice == "Pass":
                out.extend(["be", self._participle(head_lemma, lex=src_lex)])
            elif aspect == "Perf":
                out.extend(["have", self._participle(head_lemma, lex=src_lex)])
            else:
                out.append(head_lemma)
        elif voice == "Pass":
            aux = "was" if tense == "Past" else ("will be" if tense == "Fut" else ("is" if is_3sg else "are"))
            out.extend(aux.split())
            if neg:
                out.insert(1, "not")
            out.append(self._participle(head_lemma, lex=src_lex))
        elif tense == "Fut":
            out.append("will")
            if neg:
                out.append("not")
            if aspect == "Perf":
                out.extend(["have", self._participle(head_lemma, lex=src_lex)])
            else:
                out.append(head_lemma)
        elif aspect == "Perf":
            aux = "had" if tense == "Past" else ("has" if is_3sg else "have")
            out.append(aux)
            if neg:
                out.append("not")
            out.append(self._participle(head_lemma, lex=src_lex))
        elif neg:
            if head_lemma == "be":
                aux = ("was" if is_3sg else "were") if tense == "Past" else ("am" if person == "1" and number == "Sing" else ("is" if is_3sg else "are"))
                out.extend([aux, "not"])
            else:
                do_aux = "did" if tense == "Past" else ("does" if is_3sg else "do")
                out.extend([do_aux, "not", head_lemma])
        else:
            if tense == "Past":
                out.append(self._past_form(head_lemma, is_3sg, lex=src_lex))
            elif head_lemma == "be":
                if person == "1" and number == "Sing":
                    out.append("am")
                elif is_3sg:
                    out.append("is")
                else:
                    out.append("are")
            elif is_3sg:
                out.append(_inflect_uk(head_lemma, "VBZ", "s"))
            else:
                out.append(head_lemma)

        if particle:
            out.append(particle)
        return out

    @staticmethod
    def _past_form(lemma: str, is_3sg: bool, lex: Lexeme | None = None) -> str:
        if lex is not None and lex.en_past:
            return lex.en_past
        if lemma == "be":
            return "was" if is_3sg else "were"
        if lemma in _IRREGULAR_PAST:
            return _IRREGULAR_PAST[lemma]
        return _inflect_uk(lemma, "VBD", "ed")

    @staticmethod
    def _participle(lemma: str, lex: Lexeme | None = None) -> str:
        if lex is not None and lex.en_participle:
            return lex.en_participle
        if lemma in _IRREGULAR_PARTICIPLE:
            return _IRREGULAR_PARTICIPLE[lemma]
        return _inflect_uk(lemma, "VBN", "ed")
