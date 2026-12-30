"""English surface realiser: SentenceIR -> Natural British English prose via lemminflect."""

from __future__ import annotations

from typing import Literal

from lemminflect import getInflection

from strangelang_translate.models.lexicon import Lexeme
from strangelang_translate.models.state import LanguageState
from strangelang_translate.translation.disambiguation import AsymmetryDetector, apply_manual_tags_to_ir
from strangelang_translate.translation.generator import TranslationOutput
from strangelang_translate.translation.ir import SentenceIR, TokenIR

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
    "Beneficiary": "for",
    "Location": "in",
    "Goal": "to",
    "Source": "from",
    "Path": "through",
    "Instrument": "with",
    "Comitative": "with",
    "Possessor": "of",
    "Partitive": "of",
    "Essive": "as",
    "Terminative": "until",
    "Abessive": "without",
    "Proprietive": "with",
    "Translative": "into",
    "Equative": "like",
    "Causal": "because of",
    "Purposive": "for",
    "Malefactive": "against",
}

_CASE_PREP: dict[str, str] = {
    "Ine": "in",
    "Ill": "into",
    "Ela": "out of",
    "Sup": "on",
    "Subl": "onto",
    "Del": "off",
    "Ade": "at",
    "Appr": "near",
    "Term": "until",
    "Ori": "toward",
    "Abe": "without",
    "Prop": "with",
    "Trans": "into",
    "Equ": "as",
    "Sim": "like",
    "Caus": "because of",
    "Purp": "for",
    "Mal": "against",
    "Avrs": "for fear of",
}

_REFLEXIVE_BY_PERS_NUM: dict[tuple[str, str], str] = {
    ("1", "Sing"): "myself",
    ("2", "Sing"): "yourself",
    ("3", "Sing"): "himself",
    ("1", "Plur"): "ourselves",
    ("1", "Dual"): "ourselves",
    ("2", "Plur"): "yourselves",
    ("2", "Dual"): "yourselves",
    ("3", "Plur"): "themselves",
    ("3", "Dual"): "themselves",
}


def _reflexive_surface(person: str, number: str, gender: str | None = None) -> str:
    if person == "3" and number == "Sing":
        if gender == "Fem":
            return "herself"
        if gender == "Neut":
            return "itself"
        return "himself"
    return _REFLEXIVE_BY_PERS_NUM.get((person, number), "themselves")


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

    def _realise_degree_mod(
        self,
        ir: SentenceIR,
        tok: TokenIR,
        source_state: LanguageState | None = None,
    ) -> list[str]:
        m_lex = _lookup_hint_lexeme(tok, source_state)
        base_w = (
            m_lex.en_surface
            if (m_lex and m_lex.en_surface)
            else tok.concept_id.split("|")[0].replace("_", " ")
        )
        deg = tok.features.get("Degree")
        words_d: list[str] = []
        if deg == "Cmp":
            tag = "RBR" if tok.pos == "ADV" else "JJR"
            inf = getInflection(base_w.lower(), tag=tag)
            if inf and inf[0].lower() != base_w.lower():
                words_d.append(inf[0])
            else:
                words_d.extend(["more", base_w])
        elif deg == "Sup":
            tag = "RBS" if tok.pos == "ADV" else "JJS"
            inf = getInflection(base_w.lower(), tag=tag)
            if inf and inf[0].lower() != base_w.lower():
                words_d.append(inf[0])
            else:
                words_d.extend(["most", base_w])
        else:
            words_d.append(base_w)
        for cmp_c in [c for c in ir.children_of(tok.token_id) if c.dep_rel == "obl:cmp"]:
            words_d.append("than")
            words_d.extend(self._realise_np(ir, cmp_c, is_subject=False, source_state=source_state))
        return words_d

    def _realise_clause(
        self,
        ir: SentenceIR,
        c_root: TokenIR,
        *,
        is_main: bool = False,
        source_state: LanguageState | None = None,
    ) -> list[str]:
        children = ir.children_of(c_root.token_id)
        marks = [t for t in children if t.dep_rel == "mark"]
        subj = next((t for t in children if t.dep_rel in {"nsubj", "nsubj:pass"}), None)
        obj = next((t for t in children if t.dep_rel == "obj"), None)
        obls = [t for t in children if t.dep_rel in {"iobj", "obl"}]
        advs = [t for t in children if t.dep_rel == "advmod"]
        modal_aux = next((t for t in children if t.dep_rel == "aux" and t.pos == "AUX"), None)
        comps = [t for t in children if t.dep_rel in {"acomp", "attr", "oprd"}]
        ccomps = [t for t in children if t.dep_rel in {"ccomp", "xcomp"}]
        advcls = [t for t in children if t.dep_rel == "advcl"]
        conjs = [t for t in children if t.dep_rel == "conj" and t.pos in {"VERB", "AUX"}]
        ccs = [t for t in children if t.dep_rel == "cc"]

        is_question = is_main and (ir.punctuation == "?" or ir.sentence_type == "interrogative")
        is_wh = is_question and ir.question_type == "wh"
        subj_is_wh = bool(
            subj is not None
            and (
                subj.features.get("PronType") == "Int"
                or subj.concept_id.split("|", 1)[0].lower() in {"who", "what", "which"}
            )
        )

        subj_words = (
            self._realise_np(ir, subj, is_subject=True, source_state=source_state)
            if subj is not None
            else []
        )
        is_exist = c_root.features.get("Exist") in {"Pos", "Neg"} or (
            c_root.concept_id in {"be|VERB", "not_exist|VERB"}
            and subj is None
            and any(c.dep_rel == "attr" for c in children)
        )
        if (
            not subj_words
            and is_main
            and not is_exist
            and c_root.pos == "VERB"
            and c_root.features.get("Mood") != "Imp"
        ):
            r_pers = c_root.features.get("Person")
            r_num = c_root.features.get("Number", "Sing")
            if (r_pers, r_num) == ("1", "Sing"):
                subj_words = ["I"]
            elif r_pers == "1" and r_num in {"Plur", "Dual", "Trial", "Paucal"}:
                subj_words = ["we"]
            elif r_pers == "2":
                subj_words = ["you"]
            elif r_pers == "3" and r_num in {"Plur", "Dual", "Trial", "Paucal"}:
                subj_words = ["they"]
        eff_verb_tok = (
            c_root.model_copy(
                update={
                    "features": {
                        **c_root.features,
                        "Person": "3",
                        "Number": subj.features.get("Number", "Sing") if subj is not None else "Sing",
                    }
                }
            )
            if is_exist
            else c_root
        )
        verb_words = self._realise_verb_phrase(
            eff_verb_tok,
            subj,
            modal_aux=modal_aux,
            source_state=source_state,
            is_question=(is_question and not (is_wh and subj_is_wh)),
        )
        words: list[str] = []
        for mk in marks:
            words.append(mk.concept_id.split("|", 1)[0].replace("_", " "))

        # Evidentiality & Mirativity English cue adverbs (N2-1)
        if is_main:
            ev_map = {
                "Rep": "reportedly",
                "Inf": "apparently",
                "Ind": "apparently",
                "Assum": "presumably",
                "NonVis": "evidently",
            }
            ev_val = c_root.features.get("Evident", "")
            ev_adv = ev_map.get(ev_val)
            existing_advs = {a.concept_id.split("|", 1)[0].lower() for a in advs}
            if ev_adv and ev_adv not in existing_advs:
                words.append(ev_adv)
            if c_root.features.get("Mirative") == "Yes" and "surprisingly" not in existing_advs:
                words.append("surprisingly")

        # Associated Motion English realisation (N3-3)
        am_val = c_root.features.get("AssocMot", "")
        is_past = c_root.features.get("Tense") in {"Past", "RemPast"}
        am_pre: list[str] = []
        am_post: list[str] = []
        if am_val in {"And", "Prior"}:
            am_pre = ["went", "and"] if is_past else ["go", "and"]
        elif am_val == "Ven":
            am_pre = ["came", "and"] if is_past else ["come", "and"]
        elif am_val == "Conc":
            am_post = ["while", "going"]
        elif am_val == "Subseq":
            am_post = ["and", "go"]

        if is_exist and (not subj_words or (c_root.features.get("Exist") in {"Pos", "Neg"} and obj is None and not comps)):
            words.append("there")
            words.extend(verb_words)
            if subj_words:
                words.extend(subj_words)
        elif is_question and not (is_wh and subj_is_wh) and subj_words and verb_words:
            words.append(verb_words[0])
            words.extend(subj_words)
            words.extend(am_pre)
            words.extend(verb_words[1:])
        else:
            words.extend(subj_words)
            words.extend(am_pre)
            words.extend(verb_words)

        if obj is not None:
            words.extend(
                self._realise_np(ir, obj, is_subject=False, source_state=source_state, clause_subj=subj)
            )
        subj_p = c_root.features.get("Person") or (subj.features.get("Person") if subj else "3")
        subj_n = c_root.features.get("Number") or (subj.features.get("Number") if subj else "Sing")
        subj_g = c_root.features.get("Gender") or (subj.features.get("Gender") if subj else None)
        if subj_g is None and subj is not None:
            if subj.concept_id == "she|PRON":
                subj_g = "Fem"
            elif subj.concept_id == "it|PRON":
                subj_g = "Neut"
        if obj is None and c_root.features.get("Voice") == "Refl":
            words.append(_reflexive_surface(subj_p, subj_n, subj_g))
        elif c_root.features.get("Voice") == "Recip":
            has_obl_recip = any(
                o.concept_id == "each_other|PRON" or o.features.get("Recip") == "Yes"
                for o in obls
            )
            if obj is None and not has_obl_recip:
                words.extend(["each", "other"])
            elif obj is not None and not has_obl_recip:
                words.extend(["to", "each", "other"])

        for cc_cl in ccomps:
            words.extend(self._realise_clause(ir, cc_cl, is_main=False, source_state=source_state))

        for comp in comps:
            if comp.pos in {"NOUN", "PRON", "PROPN"}:
                words.extend(
                    self._realise_np(ir, comp, is_subject=False, source_state=source_state, clause_subj=subj)
                )
            else:
                words.extend(self._realise_degree_mod(ir, comp, source_state=source_state))

        for obl in obls:
            if obl.dep_rel == "vocative" or obl.semantic_role == "Vocative" or obl.features.get("Case") == "Voc":
                words.extend(
                    self._realise_np(ir, obl, is_subject=False, source_state=source_state, clause_subj=subj)
                )
            else:
                prep = (
                    obl.features.get("Prep", "").replace("_", " ")
                    or _CASE_PREP.get(obl.features.get("Case", ""), "")
                    or _ROLE_PREP.get(obl.semantic_role or "", "in")
                )
                words.append(prep)
                words.extend(
                    self._realise_np(ir, obl, is_subject=False, source_state=source_state, clause_subj=subj)
                )

        for adv in advs:
            words.extend(self._realise_degree_mod(ir, adv, source_state=source_state))
        if am_post:
            words.extend(am_post)

        if is_main and not advs:
            r_tense = c_root.features.get("Tense")
            if r_tense == "RemPast":
                words.extend(["long", "ago"])
            elif r_tense == "RemFut":
                words.append("someday")

        for av_cl in advcls:
            words.extend(self._realise_clause(ir, av_cl, is_main=False, source_state=source_state))

        # Front non-subject wh-words in English wh-questions
        if is_wh and not subj_is_wh:
            wh_set = {"who", "what", "where", "when", "why", "how", "which", "whom", "whose"}
            wh_pos = next((idx for idx, w in enumerate(words) if w.lower() in wh_set), None)
            if wh_pos is not None and wh_pos > 0:
                wh_tok = words.pop(wh_pos)
                words.insert(0, wh_tok)

        for cj_cl in conjs:
            if ccs:
                words.append(ccs[0].concept_id.split("|", 1)[0].replace("_", " "))
            words.extend(self._realise_clause(ir, cj_cl, is_main=False, source_state=source_state))

        return words

    def _render_english(self, ir: SentenceIR, source_state: LanguageState | None = None) -> str:
        root = ir.by_id(ir.root_id)
        if root is None:
            return ""
        words = self._realise_clause(ir, root, is_main=True, source_state=source_state)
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
        clause_subj: TokenIR | None = None,
    ) -> list[str]:
        if tok.concept_id == "each_other|PRON" or tok.features.get("Recip") == "Yes":
            return ["each", "other"]
        if tok.concept_id == "self|PRON" or tok.features.get("Reflex") == "Yes":
            p = tok.features.get("Person") or (clause_subj.features.get("Person") if clause_subj else "3")
            n = tok.features.get("Number") or (clause_subj.features.get("Number") if clause_subj else "Sing")
            g = tok.features.get("Gender") or (clause_subj.features.get("Gender") if clause_subj else None)
            if g is None and clause_subj is not None:
                if clause_subj.concept_id == "she|PRON":
                    g = "Fem"
                elif clause_subj.concept_id == "it|PRON":
                    g = "Neut"
            return [_reflexive_surface(p, n, g)]
        if tok.pos == "PRON":
            case = "Nom" if is_subject else "Acc"
            pron_w = _PRONOUN_SURFACES.get((tok.concept_id, case))
            if pron_w:
                return [pron_w]

        lemma = tok.concept_id.split("|")[0].replace("_", " ")
        src_lex = _lookup_hint_lexeme(tok, source_state)
        base_surface = src_lex.en_surface if (src_lex and src_lex.en_surface) else lemma
        num = tok.features.get("Number", "Sing")
        if tok.pos == "NOUN" and num in {"Plur", "Dual", "Trial", "Quadral", "Paucal", "GrPaucal"}:
            if src_lex and src_lex.en_plural:
                noun_word = src_lex.en_plural
            else:
                noun_word = _pluralise_english_surface(base_surface)
        else:
            noun_word = base_surface

        children = ir.children_of(tok.token_id)
        nummods = [c for c in children if c.dep_rel == "nummod"]
        num_words: list[str] = []
        for nm in nummods:
            nm_lex = _lookup_hint_lexeme(nm, source_state)
            num_words.append(
                nm_lex.en_surface
                if (nm_lex and nm_lex.en_surface)
                else nm.concept_id.split("|")[0].replace("_", " ")
            )
        mods = [c for c in children if c.dep_rel == "amod"]
        adj_words: list[str] = []
        for m in mods:
            adj_words.extend(self._realise_degree_mod(ir, m, source_state=source_state))
        compounds = [c for c in children if c.dep_rel == "compound"]
        comp_words: list[str] = []
        for cp in compounds:
            cp_lex = _lookup_hint_lexeme(cp, source_state)
            comp_words.append(
                cp_lex.en_surface
                if (cp_lex and cp_lex.en_surface)
                else cp.concept_id.split("|")[0].replace("_", " ")
            )
        poss = [c for c in children if c.dep_rel == "nmod:poss"]
        dets = [c for c in children if c.dep_rel == "det"]
        rel_clauses = [c for c in children if c.dep_rel == "acl:relcl"]
        np_conjs = [c for c in children if c.dep_rel == "conj"]
        np_ccs = [c for c in children if c.dep_rel == "cc"]

        if num_words:
            np_core = num_words + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Dual":
            np_core = ["two"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Trial":
            np_core = ["three"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Quadral":
            np_core = ["four"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Paucal":
            np_core = ["few"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "GrPaucal":
            np_core = ["several"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Distr":
            np_core = ["each"] + adj_words + comp_words + [noun_word]
        elif tok.pos == "NOUN" and num == "Assoc":
            np_core = adj_words + comp_words + [noun_word, "and", "company"]
        elif tok.pos == "NOUN" and num in {"Coll", "Singv"}:
            np_core = adj_words + comp_words + [noun_word]
        else:
            np_core = adj_words + comp_words + [noun_word]
        # Nominal Tense (E3-2)
        nom_tense = tok.features.get("NomTense")
        if nom_tense == "Past":
            np_core = ["former"] + np_core
        elif nom_tense == "Fut":
            np_core = ["future"] + np_core
        pron_poss_words: list[str] = []
        nom_poss_words: list[str] = []
        for p in poss:
            if p.pos == "PRON":
                pw = _PRONOUN_SURFACES.get((p.concept_id, "Gen"), p.concept_id.split("|")[0])
                pron_poss_words.append(pw)
            else:
                nom_poss_words.extend(["of"] + self._realise_np(ir, p, is_subject=False, source_state=source_state))

        det_words = [d.concept_id.split("|")[0].replace("_", " ") for d in dets if d.concept_id not in {"the|DET", "a|DET"}]
        spatial_dx = tok.features.get("Deixis", "")

        if pron_poss_words:
            np_core = pron_poss_words + np_core
        elif det_words:
            np_core = det_words + np_core
        elif spatial_dx in {"Uphill", "Downhill", "Upriver", "Downriver"}:
            np_core = ["that", spatial_dx.lower()] + np_core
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
        for rc_cl in rel_clauses:
            np_core.append("that")
            np_core.extend(self._realise_clause(ir, rc_cl, is_main=False, source_state=source_state))
        for cj in np_conjs:
            if np_ccs:
                np_core.append(np_ccs[0].concept_id.split("|", 1)[0].replace("_", " "))
            np_core.extend(self._realise_np(ir, cj, is_subject=is_subject, source_state=source_state))
        return np_core

    def _realise_verb_phrase(
        self,
        verb: TokenIR,
        subj: TokenIR | None,
        modal_aux: TokenIR | None = None,
        source_state: LanguageState | None = None,
        *,
        is_question: bool = False,
    ) -> list[str]:
        raw_concept = verb.concept_id.split("|")[0]
        src_lex = _lookup_hint_lexeme(verb, source_state)
        if raw_concept in {"not_exist", "not exist"}:
            parts = ["be"]
            neg = True
        elif src_lex and src_lex.en_surface:
            parts = src_lex.en_surface.split()
        else:
            parts = raw_concept.split("_")
        head_lemma = parts[0]
        particle = " ".join(parts[1:]) if len(parts) > 1 else ""

        tense = verb.features.get("Tense", "Pres")
        aspect = verb.features.get("Aspect", "")
        mood = verb.features.get("Mood", "")
        voice = verb.features.get("Voice", "")
        neg = (
            raw_concept in {"not_exist", "not exist"}
            or verb.features.get("Polarity") == "Neg"
            or verb.features.get("Exist") == "Neg"
        )

        person = verb.features.get("Person") or (subj.features.get("Person") if subj else "3")
        number = verb.features.get("Number") or (subj.features.get("Number") if subj else "Sing")
        is_3sg = person == "3" and number == "Sing"
        is_1sg = person == "1" and number == "Sing"
        is_perf = aspect == "Prf"
        is_prog = aspect in {"Prog", "Ipfv"}
        is_hab = aspect == "Hab"

        out: list[str] = []
        if mood == "Imp" and modal_aux is None:
            if neg:
                out.extend(["do", "not", head_lemma])
            else:
                out.append(head_lemma)
        elif mood == "Cond" and modal_aux is None:
            out.append("would")
            if neg:
                out.append("not")
            out.append(head_lemma)
        elif mood == "Opt" and modal_aux is None:
            out.append("may")
            if neg:
                out.append("not")
            out.append(head_lemma)
        elif voice == "Caus" and modal_aux is None:
            if tense in {"Past", "RemPast"}:
                out.append("made")
            elif tense in {"Fut", "RemFut"}:
                out.extend(["will", "make"])
            elif is_3sg:
                out.append("makes")
            else:
                out.append("make")
            if neg:
                out.insert(0, "not")
            out.append(head_lemma)
        elif modal_aux is not None:
            modal_word = modal_aux.concept_id.split("|")[0].replace("_", " ")
            out.append(modal_word)
            if neg:
                out.append("not")
            if voice == "Pass":
                if is_perf:
                    out.extend(["have", "been", self._participle(head_lemma, lex=src_lex)])
                else:
                    out.extend(["be", self._participle(head_lemma, lex=src_lex)])
            elif is_perf and is_prog:
                out.extend(["have", "been", self._ing_form(head_lemma)])
            elif is_perf:
                out.extend(["have", self._participle(head_lemma, lex=src_lex)])
            elif is_prog:
                out.extend(["be", self._ing_form(head_lemma)])
            else:
                out.append(head_lemma)
        elif voice == "Pass":
            if tense == "Fut":
                aux = ["will", "be"]
            elif is_perf:
                aux = ["had", "been"] if tense == "Past" else (["has", "been"] if is_3sg else ["have", "been"])
            else:
                aux = ["was" if is_3sg else "were"] if tense == "Past" else (["am"] if is_1sg else (["is"] if is_3sg else ["are"]))
            out.extend(aux)
            if neg:
                out.insert(1, "not")
            if is_prog and not is_perf:
                out.append("being")
            out.append(self._participle(head_lemma, lex=src_lex))
        elif tense == "RemFut":
            out.append("will")
            if neg:
                out.append("not")
            out.append(head_lemma)
        elif tense == "Fut":
            out.append("will")
            if neg:
                out.append("not")
            if is_perf and is_prog:
                out.extend(["have", "been", self._ing_form(head_lemma)])
            elif is_perf:
                out.extend(["have", self._participle(head_lemma, lex=src_lex)])
            elif is_prog:
                out.extend(["be", self._ing_form(head_lemma)])
            else:
                out.append(head_lemma)
        elif is_perf:
            aux_p = "had" if tense == "Past" else ("has" if is_3sg else "have")
            out.append(aux_p)
            if neg:
                out.append("not")
            if is_prog:
                out.extend(["been", self._ing_form(head_lemma)])
            else:
                out.append(self._participle(head_lemma, lex=src_lex))
        elif is_prog:
            if tense == "Past":
                be_aux = "was" if (is_3sg or is_1sg) else "were"
            else:
                be_aux = "am" if is_1sg else ("is" if is_3sg else "are")
            out.append(be_aux)
            if neg:
                out.append("not")
            out.append(self._ing_form(head_lemma))
        elif neg or (is_question and head_lemma != "be"):
            if head_lemma == "be":
                aux_b = ("was" if (is_3sg or is_1sg) else "were") if tense == "Past" else ("am" if is_1sg else ("is" if is_3sg else "are"))
                out.append(aux_b)
                if neg:
                    out.append("not")
            else:
                do_aux = "did" if tense == "Past" else ("does" if is_3sg else "do")
                out.append(do_aux)
                if neg:
                    out.append("not")
                out.append(head_lemma)
        else:
            if tense in {"Past", "RemPast"}:
                out.append(self._past_form(head_lemma, is_3sg or is_1sg, lex=src_lex))
            elif head_lemma == "be":
                if is_1sg:
                    out.append("am")
                elif is_3sg:
                    out.append("is")
                else:
                    out.append("are")
            elif is_3sg:
                out.append(_inflect_uk(head_lemma, "VBZ", "s"))
            else:
                out.append(head_lemma)

        if is_hab and "usually" not in out:
            out.insert(0, "usually")
        if particle:
            out.append(particle)
        return out

    @staticmethod
    def _ing_form(lemma: str) -> str:
        inf = getInflection(lemma, tag="VBG")
        if inf:
            return inf[0]
        if lemma.endswith("ie"):
            return lemma[:-2] + "ying"
        if lemma.endswith("e") and len(lemma) > 2 and not lemma.endswith("ee"):
            return lemma[:-1] + "ing"
        return lemma + "ing"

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
