"""English surface realiser: SentenceIR -> Natural British English prose via lemminflect."""

from __future__ import annotations

from typing import Literal

from lemminflect import getInflection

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
            text = self._render_english(preview_ir)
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
        text = self._render_english(resolved_ir)
        return TranslationOutput(
            status="complete",
            text=text,
            ir=resolved_ir,
            unresolved_prompts=unresolved if disambiguation_mode == "auto" else [],
            applied_tags={**tags, **applied},
        )

    def _render_english(self, ir: SentenceIR) -> str:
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
            words.extend(self._realise_np(ir, subj, is_subject=True))

        words.extend(self._realise_verb_phrase(root, subj, modal_aux=modal_aux))

        if obj is not None:
            words.extend(self._realise_np(ir, obj, is_subject=False))

        for obl in obls:
            prep = _ROLE_PREP.get(obl.semantic_role or "", "in")
            words.append(prep)
            words.extend(self._realise_np(ir, obl, is_subject=False))

        for adv in advs:
            words.append(adv.concept_id.split("|")[0].replace("_", " "))

        if not words:
            return ""
        text = " ".join(words)
        text = text[0].upper() + text[1:] + ir.punctuation
        return text

    def _realise_np(self, ir: SentenceIR, tok: TokenIR, is_subject: bool) -> list[str]:
        if tok.pos == "PRON":
            case = "Nom" if is_subject else "Acc"
            pron_w = _PRONOUN_SURFACES.get((tok.concept_id, case))
            if pron_w:
                return [pron_w]

        lemma = tok.concept_id.split("|")[0].replace("_", " ")
        num = tok.features.get("Number", "Sing")
        if tok.pos == "NOUN" and num == "Plur":
            noun_word = _inflect_uk(lemma, "NNS", "s")
        else:
            noun_word = lemma

        mods = [c for c in ir.children_of(tok.token_id) if c.dep_rel == "amod"]
        adj_words = [m.concept_id.split("|")[0].replace("_", " ") for m in mods]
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
                nom_poss_words.extend(["of"] + self._realise_np(ir, p, is_subject=False))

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
    ) -> list[str]:
        raw_concept = verb.concept_id.split("|")[0]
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
                out.extend(["be", self._participle(head_lemma)])
            elif aspect == "Perf":
                out.extend(["have", self._participle(head_lemma)])
            else:
                out.append(head_lemma)
        elif voice == "Pass":
            aux = "was" if tense == "Past" else ("will be" if tense == "Fut" else ("is" if is_3sg else "are"))
            out.extend(aux.split())
            if neg:
                out.insert(1, "not")
            out.append(self._participle(head_lemma))
        elif tense == "Fut":
            out.append("will")
            if neg:
                out.append("not")
            if aspect == "Perf":
                out.extend(["have", self._participle(head_lemma)])
            else:
                out.append(head_lemma)
        elif aspect == "Perf":
            aux = "had" if tense == "Past" else ("has" if is_3sg else "have")
            out.append(aux)
            if neg:
                out.append("not")
            out.append(self._participle(head_lemma))
        elif neg:
            if head_lemma == "be":
                aux = ("was" if is_3sg else "were") if tense == "Past" else ("am" if person == "1" and number == "Sing" else ("is" if is_3sg else "are"))
                out.extend([aux, "not"])
            else:
                do_aux = "did" if tense == "Past" else ("does" if is_3sg else "do")
                out.extend([do_aux, "not", head_lemma])
        else:
            if tense == "Past":
                out.append(self._past_form(head_lemma, is_3sg))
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
    def _past_form(lemma: str, is_3sg: bool) -> str:
        if lemma == "be":
            return "was" if is_3sg else "were"
        if lemma in _IRREGULAR_PAST:
            return _IRREGULAR_PAST[lemma]
        return _inflect_uk(lemma, "VBD", "ed")

    @staticmethod
    def _participle(lemma: str) -> str:
        if lemma in _IRREGULAR_PARTICIPLE:
            return _IRREGULAR_PARTICIPLE[lemma]
        return _inflect_uk(lemma, "VBN", "ed")
