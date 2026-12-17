"""Multi-Word Expression (MWE), phrasal verb, and periphrastic TAM normaliser."""

from __future__ import annotations

import copy
import re

from strangelang_translator.models.lexicon import UniversalPOS
from strangelang_translator.translation.ir import SentenceIR, TokenIR
from strangelang_translator.translation.parsers.base import RawUDParse, RawUDToken

# Registered English phrasal/prepositional verbs -> canonical concept IDs
PHRASAL_VERBS: dict[tuple[str, str], str] = {
    ("look", "up"): "look_up|VERB",
    ("look", "after"): "look_after|VERB",
    ("give", "up"): "give_up|VERB",
    ("run", "into"): "run_into|VERB",
    ("burn", "up"): "burn_up|VERB",
    ("pick", "up"): "pick_up|VERB",
    ("put", "on"): "put_on|VERB",
    ("set", "up"): "set_up|VERB",
    ("sit", "down"): "sit_down|VERB",
    ("stand", "up"): "stand_up|VERB",
    ("take", "off"): "take_off|VERB",
    ("turn", "on"): "turn_on|VERB",
    ("wake", "up"): "wake_up|VERB",
}

_PREP_ROLE_MAP: dict[str, str] = {
    "to": "Recipient",
    "for": "Recipient",
    "in": "Location",
    "at": "Location",
    "on": "Location",
    "from": "Source",
    "with": "Instrument",
    "of": "Possessor",
}

PERSON_TITLES: set[str] = {
    "captain",
    "sir",
    "madam",
    "madame",
    "monsieur",
    "lord",
    "lady",
    "king",
    "queen",
    "prince",
    "princess",
    "duke",
    "duchess",
    "count",
    "countess",
    "baron",
    "doctor",
    "father",
    "brother",
    "sister",
    "general",
    "colonel",
    "major",
    "lieutenant",
    "sergeant",
    "admiral",
    "marshal",
    "emperor",
    "empress",
    "president",
    "professor",
    "master",
    "mistress",
    "mr",
    "mrs",
    "miss",
}

_TRANSLATABLE_PROPER_GENERICS: set[str] = PERSON_TITLES | {
    "cape",
    "island",
    "fort",
    "mount",
    "mountain",
    "bay",
    "harbor",
    "harbour",
    "port",
    "sea",
    "river",
    "lake",
    "strait",
    "gulf",
    "point",
    "peninsula",
    "hill",
    "valley",
    "bridge",
    "street",
    "road",
    "square",
    "castle",
    "palace",
    "tower",
    "cathedral",
    "church",
    "abbey",
    "hotel",
    "inn",
}

_NOBILIARY_PARTICLES: frozenset[str] = frozenset(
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

_PRON_LEMMAS: dict[str, str] = {
    "i": "i|PRON",
    "me": "i|PRON",
    "my": "i|PRON",
    "mine": "i|PRON",
    "you": "you|PRON",
    "your": "you|PRON",
    "yours": "you|PRON",
    "he": "he|PRON",
    "him": "he|PRON",
    "his": "he|PRON",
    "she": "she|PRON",
    "her": "she|PRON",
    "hers": "she|PRON",
    "it": "it|PRON",
    "its": "it|PRON",
    "we": "we|PRON",
    "us": "we|PRON",
    "our": "we|PRON",
    "ours": "we|PRON",
    "they": "they|PRON",
    "them": "they|PRON",
    "their": "they|PRON",
    "theirs": "they|PRON",
}

_POSS_PRON_MAP: dict[str, tuple[str, dict[str, str], list[str]]] = {
    "mine": ("i|PRON", {"Person": "1", "Number": "Sing"}, []),
    "yours": ("you|PRON", {"Person": "2"}, ["Number"]),
    "his": ("he|PRON", {"Person": "3", "Number": "Sing", "Gender": "Masc"}, []),
    "hers": ("she|PRON", {"Person": "3", "Number": "Sing", "Gender": "Fem"}, []),
    "ours": ("we|PRON", {"Person": "1", "Number": "Plur"}, ["Clusivity"]),
    "theirs": ("they|PRON", {"Person": "3", "Number": "Plur"}, []),
}


_US_TO_UK_LEMMAS: dict[str, str] = {
    "color": "colour",
    "harbor": "harbour",
    "neighbor": "neighbour",
    "armor": "armour",
    "honor": "honour",
    "favor": "favour",
    "flavor": "flavour",
    "labor": "labour",
    "rumor": "rumour",
    "vapor": "vapour",
    "gray": "grey",
    "plow": "plough",
    "center": "centre",
    "theater": "theatre",
    "defense": "defence",
    "offense": "offence",
    "analyze": "analyse",
    "realize": "realise",
    "organize": "organise",
    "recognize": "recognise",
    "generalize": "generalise",
    "specialize": "specialise",
}

_IZE_KEEP = {"size", "seize", "prize", "capsize"}


def _normalise_to_uk_lemma(lemma: str) -> str:
    if lemma in _US_TO_UK_LEMMAS:
        return _US_TO_UK_LEMMAS[lemma]
    if lemma.endswith("ize") and len(lemma) > 4 and lemma not in _IZE_KEEP:
        return lemma[:-3] + "ise"
    return lemma


CALENDAR_NOUNS: set[str] = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
}

_ORDINAL_NUM_RE = re.compile(r"^(\d+)(st|nd|rd|th)$", re.IGNORECASE)

_MODAL_AUX_LEMMAS: dict[str, str] = {
    "can": "can",
    "ca": "can",
    "could": "could",
    "may": "may",
    "might": "might",
    "must": "must",
    "should": "should",
    "would": "would",
}


def _is_valid_english_verb_form(word: str) -> bool:
    """Return True if *word* is an attested English verb surface (base/present/past)."""
    low = word.lower()
    if not low.isalpha() or len(low) < 2:
        return False
    try:
        import lemminflect

        inflections = lemminflect.getAllInflections(low, upos="VERB")
        return any(tag in inflections for tag in ("VB", "VBP", "VBD", "VBZ"))
    except ImportError:
        return False


def _repair_ud_parse(parse: RawUDParse) -> list[RawUDToken]:
    """Repair common English UD misparses on short SVO clauses and copulas."""
    tokens = [copy.deepcopy(t) for t in parse.tokens]
    by_id = {t.token_id: t for t in tokens}

    # Rule R3: Promote root copula AUX ('is'/'was') to VERB so it maps to be|VERB
    for t in tokens:
        if t.dep_rel == "root" and t.upos == "AUX" and t.lemma == "be":
            t.upos = "VERB"

    # Rule R1: DET + NOUN compound attached to finite VERB lacking an nsubj
    for v in tokens:
        if v.upos != "VERB":
            continue
        has_subj = any(
            c.head_id == v.token_id and c.dep_rel in {"nsubj", "nsubj:pass"}
            for c in tokens
        )
        if has_subj:
            continue
        comp_subjs = [
            c
            for c in tokens
            if c.head_id == v.token_id
            and c.dep_rel == "compound"
            and c.upos in {"NOUN", "PROPN"}
            and c.token_id < v.token_id
        ]
        if comp_subjs:
            subj = comp_subjs[-1]
            subj.dep_rel = "nsubj"
            for d in tokens:
                if (
                    d.head_id == v.token_id
                    and d.dep_rel == "det"
                    and d.token_id < subj.token_id
                ):
                    d.head_id = subj.token_id

    # Rule R2: Sentence with no VERB misparsed as DET + compound + PLUR NOUN(root) (+ appos)
    if not any(t.upos == "VERB" for t in tokens):
        root = next((t for t in tokens if t.dep_rel == "root" or t.head_id < 0), None)
        if (
            root is not None
            and root.upos == "NOUN"
            and root.features.get("Number") == "Plur"
            and root.text.lower().endswith("s")
        ):
            comp_subjs = [
                c
                for c in tokens
                if c.head_id == root.token_id
                and c.dep_rel == "compound"
                and c.upos in {"NOUN", "PROPN"}
                and c.token_id < root.token_id
            ]
            if comp_subjs:
                subj = comp_subjs[-1]
                det = next(
                    (
                        d
                        for d in tokens
                        if d.head_id == root.token_id
                        and d.dep_rel == "det"
                        and d.token_id < subj.token_id
                    ),
                    None,
                )
                obj = next(
                    (
                        o
                        for o in tokens
                        if o.head_id == root.token_id
                        and o.dep_rel == "appos"
                        and o.token_id > root.token_id
                    ),
                    None,
                )
                if (det is not None and det.lemma in {"a", "an"}) or (
                    obj is not None and "," not in parse.raw_text
                ):
                    root.upos = "VERB"
                    root.features = {
                        "Tense": "Pres",
                        "Person": "3",
                        "Number": "Sing",
                        "VerbForm": "Fin",
                    }
                    subj.dep_rel = "nsubj"
                    if det is not None and det.head_id in by_id:
                        det.head_id = subj.token_id
                    if obj is not None:
                        obj.dep_rel = "obj"

    # Rule R4: Retag generic geographic/architectural/title PROPNs paired with a proper name
    # (e.g. "Cape Morgiou", "Fort Saint-Jean", "Captain Leclere") as translatable NOUNs.
    propn_snapshot = {t.token_id: (t.upos == "PROPN") for t in tokens}
    for i, t in enumerate(tokens):
        if not propn_snapshot.get(t.token_id):
            continue
        low = t.lemma.lower()
        if low not in _TRANSLATABLE_PROPER_GENERICS:
            continue
        prev_is_hyphen = i > 0 and tokens[i - 1].text in {"-", "–", "—"}
        next_is_hyphen = i + 1 < len(tokens) and tokens[i + 1].text in {"-", "–", "—"}
        if prev_is_hyphen or next_is_hyphen:
            continue
        has_paired_propn = (
            (t.head_id >= 0 and propn_snapshot.get(t.head_id, False))
            or any(
                c.head_id == t.token_id and propn_snapshot.get(c.token_id, False)
                for c in tokens
            )
            or (i > 0 and propn_snapshot.get(tokens[i - 1].token_id, False))
            or (i + 1 < len(tokens) and propn_snapshot.get(tokens[i + 1].token_id, False))
        )
        if has_paired_propn:
            t.upos = "NOUN"
            t.lemma = low

    # Rule R7: Attach adjacent PROPN mis-parsed as sibling advmod/npadvmod onto preceding PERSON_TITLES head
    # (e.g. "lost our brave Captain Leclere" where Leclere attaches to "lost" as advmod).
    for i in range(len(tokens) - 1):
        title_tok = tokens[i]
        name_tok = tokens[i + 1]
        if (
            title_tok.upos == "NOUN"
            and title_tok.lemma.lower() in PERSON_TITLES
            and name_tok.upos == "PROPN"
            and name_tok.head_id == title_tok.head_id
            and name_tok.dep_rel in {"advmod", "npadvmod", "appos"}
        ):
            name_tok.head_id = title_tok.token_id
            name_tok.dep_rel = "appos"

    # Rule R5: Promote 's/’s genitive-marked nmod heads (e.g. "a raven's wing") to nmod:poss
    for t in tokens:
        if t.dep_rel == "case" and t.text.lower() in {"'s", "’s", "'"} and t.head_id >= 0:
            head_tok = by_id.get(t.head_id)
            if head_tok is not None and head_tok.dep_rel == "nmod":
                head_tok.dep_rel = "nmod:poss"

    # Rule R6: Reattach singular indefinite determiners ("a"/"an") from plural nmod:poss
    # modifiers (e.g. "a three months' voyage") onto their singular NOUN head.
    for d in tokens:
        if d.dep_rel == "det" and d.lemma in {"a", "an"} and d.head_id >= 0:
            h = by_id.get(d.head_id)
            if h is None or h.dep_rel != "nmod:poss" or h.features.get("Number") != "Plur":
                continue
            p = by_id.get(h.head_id)
            if p is not None and p.upos == "NOUN" and p.features.get("Number", "Sing") == "Sing":
                d.head_id = p.token_id

    # Rule R8: Retag English months & weekdays marked PROPN to translatable NOUNs
    for t in tokens:
        if t.upos == "PROPN" and t.text.lower() in CALENDAR_NOUNS:
            t.upos = "NOUN"
            t.lemma = t.text.lower()

    # Rule R10: Retag lowercase English common nouns mis-tagged as PROPN by spaCy
    # (e.g. "the xylophone", "a platypus"), while preserving nobiliary particles
    # adjacent to capitalised proper names (e.g. "Ludwig van Beethoven").
    has_any_upper = any(any(ch.isupper() for ch in tok.text) for tok in tokens)
    for i, t in enumerate(tokens):
        if t.upos != "PROPN" or not t.text.isalpha() or not t.text.islower() or len(t.text) < 2:
            continue
        if t.text in _NOBILIARY_PARTICLES:
            prev_cap = i > 0 and tokens[i - 1].upos == "PROPN" and tokens[i - 1].text[:1].isupper()
            next_cap = (
                i + 1 < len(tokens)
                and tokens[i + 1].upos == "PROPN"
                and tokens[i + 1].text[:1].isupper()
            )
            if prev_cap or next_cap:
                continue
        has_noun_dep = any(
            c.head_id == t.token_id and c.dep_rel in {"det", "amod", "nummod", "nmod:poss"}
            for c in tokens
        )
        if not (has_any_upper or has_noun_dep):
            continue
        t.upos = "NOUN"
        if t.lemma.lower() == t.text and t.text.endswith("s") and len(t.text) > 3:
            try:
                import lemminflect

                lemmas = lemminflect.getLemma(t.text, upos="NOUN")
                t.lemma = lemmas[0].lower() if lemmas else t.text.lower()
            except ImportError:
                t.lemma = t.text.lower()
        else:
            t.lemma = t.lemma.lower()

    # Rule R9b: Retag prenominal participial modifiers ('the broken sword', 'the burning ship') VERB -> ADJ
    for t in tokens:
        if t.upos == "VERB" and t.dep_rel == "amod" and t.head_id >= 0:
            h = by_id.get(t.head_id)
            if h is not None and h.upos in {"NOUN", "PROPN"}:
                t.upos = "ADJ"
                t.lemma = t.text.lower()
                t.features.pop("VerbForm", None)
                t.features.pop("Tense", None)
                t.features.pop("Aspect", None)

    # Rule R11: Garden-path, plural-subject homograph, and bare-imperative verbless clause repairs
    has_predicate = any(
        t.upos == "VERB" or (t.upos == "AUX" and t.lemma == "be") for t in tokens
    )
    if not has_predicate and len(tokens) >= 2:
        root_cand = next((t for t in tokens if t.dep_rel == "root" or t.head_id < 0), None)

        # 11a: DET + ADJ + NOUN(verb) + NP garden path (e.g. "The old man the boat.")
        if (
            root_cand is not None
            and root_cand.upos == "NOUN"
            and _is_valid_english_verb_form(root_cand.text)
        ):
            adj_subj = next(
                (
                    c
                    for c in tokens
                    if c.head_id == root_cand.token_id
                    and c.dep_rel == "amod"
                    and c.upos == "ADJ"
                    and c.token_id < root_cand.token_id
                ),
                None,
            )
            obj_cand = next(
                (
                    c
                    for c in tokens
                    if c.head_id == root_cand.token_id
                    and c.dep_rel in {"appos", "dep", "npadvmod", "nmod", "obj", "dobj"}
                    and c.upos in {"NOUN", "PROPN", "PRON"}
                    and c.token_id > root_cand.token_id
                ),
                None,
            )
            has_mid_adp = (
                obj_cand is not None
                and any(
                    t.upos == "ADP" and root_cand.token_id < t.token_id < obj_cand.token_id
                    for t in tokens
                )
            )
            if adj_subj is not None and obj_cand is not None and not has_mid_adp and "," not in parse.raw_text:
                lead_det = next(
                    (
                        d
                        for d in tokens
                        if d.head_id == root_cand.token_id
                        and d.dep_rel == "det"
                        and d.token_id < adj_subj.token_id
                    ),
                    None,
                )
                if lead_det is not None:
                    lead_det.head_id = adj_subj.token_id
                adj_subj.dep_rel = "nsubj"
                adj_subj.features["Number"] = "Plur"
                root_cand.upos = "VERB"
                root_cand.lemma = root_cand.lemma.lower()
                root_cand.features = {
                    "Tense": "Pres",
                    "Person": "3",
                    "Number": "Plur",
                    "VerbForm": "Fin",
                }
                obj_cand.head_id = root_cand.token_id
                obj_cand.dep_rel = "obj"
                has_predicate = True

        # 11b: Plural subject + unmarked verb homograph ("The knights ship the gold." / "The ships dock.")
        if (
            not has_predicate
            and root_cand is not None
            and root_cand.upos == "NOUN"
            and _is_valid_english_verb_form(root_cand.text)
            and "," not in parse.raw_text
        ):
            plur_subj = next(
                (
                    c
                    for c in tokens
                    if c.head_id == root_cand.token_id
                    and c.upos in {"NOUN", "PROPN", "PRON"}
                    and (c.features.get("Number") == "Plur" or c.upos == "PRON")
                    and c.dep_rel in {"compound", "nsubj", "nmod"}
                    and c.token_id < root_cand.token_id
                ),
                None,
            )
            obj_cand = next(
                (
                    c
                    for c in tokens
                    if c.head_id == root_cand.token_id
                    and c.dep_rel in {"appos", "dep", "npadvmod", "nmod", "obj", "dobj"}
                    and c.upos in {"NOUN", "PROPN", "PRON"}
                    and c.token_id > root_cand.token_id
                ),
                None,
            )
            is_final_intrans = root_cand.token_id == tokens[-1].token_id
            if plur_subj is not None and (obj_cand is not None or is_final_intrans):
                for d in tokens:
                    if d.head_id == root_cand.token_id and d.dep_rel == "det" and d.token_id < plur_subj.token_id:
                        d.head_id = plur_subj.token_id
                plur_subj.dep_rel = "nsubj"
                root_cand.upos = "VERB"
                root_cand.lemma = root_cand.lemma.lower()
                root_cand.features = {
                    "Tense": "Pres",
                    "Person": "3",
                    "Number": "Plur",
                    "VerbForm": "Fin",
                }
                if obj_cand is not None:
                    obj_cand.head_id = root_cand.token_id
                    obj_cand.dep_rel = "obj"
                has_predicate = True

        # 11c: Bare imperative verb homograph ("Fire the cannon!", "Ship the gold.")
        if (
            not has_predicate
            and "," not in parse.raw_text
            and tokens[0].upos in {"NOUN", "PROPN"}
            and tokens[0].lemma.lower() not in (_TRANSLATABLE_PROPER_GENERICS | CALENDAR_NOUNS)
            and _is_valid_english_verb_form(tokens[0].text)
            and (
                tokens[1].upos in {"DET", "PRON"}
                or any(c.upos == "DET" and c.token_id == 1 for c in tokens)
            )
        ):
            imp = tokens[0]
            obj_tok = next(
                (t for t in tokens[1:] if t.upos in {"NOUN", "PROPN", "PRON"}),
                None,
            )
            if obj_tok is not None:
                imp.upos = "VERB"
                imp.lemma = imp.text.lower()
                imp.head_id = -1
                imp.dep_rel = "root"
                imp.features = {"Mood": "Imp", "VerbForm": "Inf", "Tense": "Pres"}
                obj_tok.head_id = imp.token_id
                obj_tok.dep_rel = "obj"
                if tokens[1].upos == "DET":
                    tokens[1].head_id = obj_tok.token_id
                    tokens[1].dep_rel = "det"

    # Rule R9: Decompose numeric ordinals ("24th", "1st", "2nd", "3rd") into NumValue + NumType=Ord
    for t in tokens:
        m = _ORDINAL_NUM_RE.match(t.text)
        if m is not None:
            num_str, sfx = m.group(1), m.group(2).lower()
            t.features["NumType"] = "Ord"
            t.features["NumValue"] = num_str
            t.features["SourceOrdSuffix"] = sfx
            num_int = int(num_str)
            if num_int % 100 not in {11, 12, 13} and num_int % 10 in {1, 2, 3}:
                t.features["OrdClass"] = str(num_int % 10)

    return tokens


class MWENormaliser:
    """Transforms a RawUDParse into an abstract SentenceIR."""

    def normalise(self, parse: RawUDParse) -> SentenceIR:
        tokens = _repair_ud_parse(parse)
        absorbed_ids: set[int] = set()
        merged_concepts: dict[int, tuple[str, str]] = {}
        extra_features: dict[int, dict[str, str]] = {}
        extra_underspecified: dict[int, list[str]] = {}
        pos_overrides: dict[int, UniversalPOS] = {}
        semantic_roles: dict[int, str] = {}
        reparent: dict[int, tuple[int, str]] = {}

        # 1. Idiom check: "kick the bucket" -> die|VERB
        lemmas_seq = [t.lemma for t in tokens]
        for i in range(len(tokens) - 2):
            if lemmas_seq[i : i + 3] == ["kick", "the", "bucket"]:
                merged_concepts[tokens[i].token_id] = ("die|VERB", "kick the bucket")
                absorbed_ids.add(tokens[i + 1].token_id)
                absorbed_ids.add(tokens[i + 2].token_id)

        # 2. Phrasal verbs (verb + prt or verb + registered prep)
        for tok in tokens:
            if tok.token_id in absorbed_ids:
                continue
            if tok.dep_rel == "prt" and tok.head_id >= 0:
                head = tokens[tok.head_id]
                key = (head.lemma, tok.lemma)
                cid = PHRASAL_VERBS.get(key, f"{head.lemma}_{tok.lemma}|VERB")
                merged_concepts[head.token_id] = (cid, f"{head.text} {tok.text}")
                absorbed_ids.add(tok.token_id)
            elif tok.dep_rel == "prep" and tok.head_id >= 0:
                head = tokens[tok.head_id]
                key = (head.lemma, tok.lemma)
                if head.upos == "VERB" and key in PHRASAL_VERBS:
                    # Re-attach pobj directly to verb as obj if verb+prep forms a phrasal verb
                    merged_concepts[head.token_id] = (PHRASAL_VERBS[key], f"{head.text} {tok.text}")
                    absorbed_ids.add(tok.token_id)
                    for child in tokens:
                        if child.head_id == tok.token_id and child.dep_rel == "pobj":
                            reparent[child.token_id] = (head.token_id, "obj")

        # 3. Collapse auxiliaries, negation, determiners, and prepositional semantic roles
        for tok in tokens:
            if tok.token_id in absorbed_ids:
                continue
            if tok.dep_rel in {"aux", "aux:pass"} and tok.head_id >= 0:
                modal_key = _MODAL_AUX_LEMMAS.get(tok.lemma.lower()) or _MODAL_AUX_LEMMAS.get(
                    tok.text.lower()
                )
                if modal_key is not None:
                    merged_concepts[tok.token_id] = (f"{modal_key}|AUX", tok.text)
                    pos_overrides[tok.token_id] = "AUX"
                    continue
                ef = extra_features.setdefault(tok.head_id, {})
                if tok.lemma in {"will", "shall"}:
                    ef["Tense"] = "Fut"
                elif tok.lemma == "do":
                    if tok.features.get("Tense") == "Past" or tok.text.lower() == "did":
                        ef["Tense"] = "Past"
                    elif "Tense" not in ef:
                        ef.setdefault("Tense", "Pres")
                elif tok.lemma == "have":
                    ef["Aspect"] = "Perf"
                elif tok.lemma == "be":
                    if tok.dep_rel == "aux:pass":
                        ef["Voice"] = "Pass"
                    else:
                        ef["Aspect"] = "Prog"
                absorbed_ids.add(tok.token_id)

            elif (tok.dep_rel == "neg" or (tok.upos == "PART" and tok.lemma in {"not", "n't"})) and tok.head_id >= 0:
                extra_features.setdefault(tok.head_id, {})["Polarity"] = "Neg"
                absorbed_ids.add(tok.token_id)

            elif tok.dep_rel == "det" and tok.head_id >= 0 and tok.lemma in {"the", "a", "an"}:
                ef = extra_features.setdefault(tok.head_id, {})
                ef["Definiteness"] = "Def" if tok.lemma == "the" else "Ind"
                absorbed_ids.add(tok.token_id)

            elif tok.dep_rel == "case" and tok.lemma in {"'s", "’s", "'"} and tok.head_id >= 0:
                # Absorb Saxon genitive clitic; head noun retains nmod:poss link
                absorbed_ids.add(tok.token_id)

            elif tok.dep_rel in {"prep", "dative", "case"} and tok.head_id >= 0:
                role = _PREP_ROLE_MAP.get(tok.lemma)
                if role:
                    # Find pobj under this prep
                    pobjs = [c for c in tokens if c.head_id == tok.token_id and c.dep_rel == "pobj"]
                    if pobjs:
                        head_tok = tokens[tok.head_id]
                        for child in pobjs:
                            low_child = child.text.lower()
                            if role == "Possessor" and low_child in _POSS_PRON_MAP:
                                p_cid, p_feats, p_under = _POSS_PRON_MAP[low_child]
                                merged_concepts[child.token_id] = (p_cid, child.text)
                                pos_overrides[child.token_id] = "PRON"
                                ef = extra_features.setdefault(child.token_id, {})
                                ef.update(p_feats)
                                ef["PossForm"] = "Analytic"
                                if p_under:
                                    extra_underspecified[child.token_id] = p_under
                                reparent[child.token_id] = (tok.head_id, "nmod:poss")
                            elif role == "Possessor" and head_tok.upos in {"NOUN", "PROPN"}:
                                extra_features.setdefault(child.token_id, {})["PossForm"] = "Analytic"
                                reparent[child.token_id] = (tok.head_id, "nmod:poss")
                            else:
                                reparent[child.token_id] = (
                                    tok.head_id,
                                    "iobj" if role == "Recipient" else "obl",
                                )
                            semantic_roles[child.token_id] = role
                        absorbed_ids.add(tok.token_id)
                    else:
                        semantic_roles[tok.head_id] = role
                        absorbed_ids.add(tok.token_id)

        # 4. Build normalized TokenIR list with compacted IDs
        kept = [t for t in tokens if t.token_id not in absorbed_ids]
        old_to_new = {t.token_id: new_i for new_i, t in enumerate(kept)}

        ir_tokens: list[TokenIR] = []
        root_id = 0
        for t in kept:
            new_id = old_to_new[t.token_id]
            raw_head, raw_dep = reparent.get(t.token_id, (t.head_id, t.dep_rel))
            if raw_dep == "dative":
                raw_dep = "iobj"
                semantic_roles.setdefault(t.token_id, "Recipient")

            # Follow reparented head chain if head was absorbed
            while raw_head in absorbed_ids and raw_head >= 0:
                raw_head = tokens[raw_head].head_id
            new_head = -1 if raw_head < 0 else old_to_new.get(raw_head, -1)
            if new_head == -1 or raw_dep == "root":
                root_id = new_id
                raw_dep = "root"

            feats = dict(t.features)
            feats.update(extra_features.get(t.token_id, {}))

            # Clean auxiliary-modified main verbs from VBP/VB default to finite Tense
            if t.upos == "VERB" and "Tense" not in feats:
                feats["Tense"] = "Pres"

            # Canonicalise concept ID (mapping US spellings onto British canonical concepts)
            norm_lemma = _normalise_to_uk_lemma(t.lemma)
            eff_pos: UniversalPOS = pos_overrides.get(t.token_id, t.upos)
            under = list(extra_underspecified.get(t.token_id, t.underspecified_features))
            if t.token_id in merged_concepts:
                cid, span = merged_concepts[t.token_id]
                pos = eff_pos if t.token_id in pos_overrides else "VERB"
            elif eff_pos == "PRON":
                cid = _PRON_LEMMAS.get(t.lemma, f"{norm_lemma}|PRON")
                span = t.text
                pos = "PRON"
            elif eff_pos == "PROPN":
                cid = f"{t.text}|PROPN"
                span = t.text
                pos = "PROPN"
            else:
                cid = f"{norm_lemma}|{eff_pos}"
                span = t.text
                pos = eff_pos

            ir_tokens.append(
                TokenIR(
                    token_id=new_id,
                    head_id=new_head,
                    dep_rel=raw_dep,
                    concept_id=cid,
                    pos=pos,
                    features=feats,
                    underspecified_features=under,
                    semantic_role=semantic_roles.get(t.token_id),
                    source_span=span,
                    proper_noun_literal=t.text if eff_pos == "PROPN" else None,
                )
            )

        return SentenceIR(
            tokens=ir_tokens,
            root_id=root_id,
            sentence_type=parse.sentence_type,  # type: ignore[arg-type]
            punctuation=parse.punctuation,
            raw_text=parse.raw_text,
        )
