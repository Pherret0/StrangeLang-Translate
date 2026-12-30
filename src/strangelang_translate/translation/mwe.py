"""Multi-Word Expression (MWE), phrasal verb, and periphrastic TAM normaliser."""

from __future__ import annotations

import copy
import re

from strangelang_translate.models.lexicon import UniversalPOS
from strangelang_translate.translation.ir import SentenceIR, TokenIR
from strangelang_translate.translation.parsers.base import RawUDParse, RawUDToken

# Registered English phrasal/prepositional verbs -> canonical concept IDs (E2-5 expanded)
PHRASAL_VERBS: dict[tuple[str, str], str] = {
    ("look", "up"): "look_up|VERB",
    ("look", "after"): "look_after|VERB",
    ("look", "for"): "look_for|VERB",
    ("look", "out"): "look_out|VERB",
    ("give", "up"): "give_up|VERB",
    ("give", "back"): "give_back|VERB",
    ("give", "in"): "give_in|VERB",
    ("run", "into"): "run_into|VERB",
    ("run", "away"): "run_away|VERB",
    ("run", "out"): "run_out|VERB",
    ("burn", "up"): "burn_up|VERB",
    ("pick", "up"): "pick_up|VERB",
    ("put", "on"): "put_on|VERB",
    ("put", "away"): "put_away|VERB",
    ("put", "down"): "put_down|VERB",
    ("put", "off"): "put_off|VERB",
    ("put", "out"): "put_out|VERB",
    ("set", "up"): "set_up|VERB",
    ("set", "off"): "set_off|VERB",
    ("sit", "down"): "sit_down|VERB",
    ("stand", "up"): "stand_up|VERB",
    ("take", "off"): "take_off|VERB",
    ("take", "away"): "take_away|VERB",
    ("take", "back"): "take_back|VERB",
    ("take", "over"): "take_over|VERB",
    ("turn", "on"): "turn_on|VERB",
    ("turn", "off"): "turn_off|VERB",
    ("turn", "around"): "turn_around|VERB",
    ("turn", "down"): "turn_down|VERB",
    ("wake", "up"): "wake_up|VERB",
    ("break", "down"): "break_down|VERB",
    ("break", "in"): "break_in|VERB",
    ("break", "out"): "break_out|VERB",
    ("bring", "up"): "bring_up|VERB",
    ("call", "off"): "call_off|VERB",
    ("carry", "out"): "carry_out|VERB",
    ("check", "out"): "check_out|VERB",
    ("come", "back"): "come_back|VERB",
    ("come", "in"): "come_in|VERB",
    ("cut", "off"): "cut_off|VERB",
    ("fall", "apart"): "fall_apart|VERB",
    ("find", "out"): "find_out|VERB",
    ("get", "away"): "get_away|VERB",
    ("get", "back"): "get_back|VERB",
    ("get", "up"): "get_up|VERB",
    ("go", "back"): "go_back|VERB",
    ("go", "on"): "go_on|VERB",
    ("go", "out"): "go_out|VERB",
    ("grow", "up"): "grow_up|VERB",
    ("hang", "on"): "hang_on|VERB",
    ("hold", "on"): "hold_on|VERB",
    ("keep", "on"): "keep_on|VERB",
    ("lay", "down"): "lay_down|VERB",
    ("let", "go"): "let_go|VERB",
    ("make", "up"): "make_up|VERB",
    ("move", "on"): "move_on|VERB",
    ("pass", "away"): "pass_away|VERB",
    ("pass", "out"): "pass_out|VERB",
    ("point", "out"): "point_out|VERB",
    ("pull", "off"): "pull_off|VERB",
    ("show", "up"): "show_up|VERB",
    ("shut", "down"): "shut_down|VERB",
    ("throw", "away"): "throw_away|VERB",
    ("work", "out"): "work_out|VERB",
}

_TWO_WORD_PREPS: dict[tuple[str, str], tuple[str, str]] = {
    ("out", "of"): ("out_of", "Source"),
    ("off", "of"): ("off_of", "Source"),
    ("up", "to"): ("up_to", "Terminative"),
    ("because", "of"): ("because_of", "Causal"),
}

_PREP_ROLE_MAP: dict[str, str] = {
    "to": "Recipient",
    "for": "Beneficiary",
    "in": "Location",
    "inside": "Location",
    "within": "Location",
    "at": "Location",
    "on": "Location",
    "upon": "Location",
    "near": "Location",
    "beside": "Location",
    "by": "Location",
    "into": "Goal",
    "toward": "Goal",
    "towards": "Goal",
    "onto": "Goal",
    "from": "Source",
    "off": "Source",
    "through": "Path",
    "along": "Path",
    "across": "Path",
    "with": "Instrument",
    "as": "Essive",
    "of": "Possessor",
    "until": "Terminative",
    "without": "Abessive",
    "against": "Malefactive",
    "like": "Equative",
}

_ANIMATE_COMITATIVE_LEMMAS: frozenset[str] = frozenset({
    "person", "people", "man", "woman", "child", "boy", "girl", "friend", "enemy",
    "brother", "sister", "mother", "father", "son", "daughter", "husband", "wife",
    "king", "queen", "prince", "princess", "lord", "lady", "captain", "doctor",
    "teacher", "warrior", "knight", "hunter", "stranger", "neighbour", "neighbor",
    "dog", "cat", "horse", "wolf", "bird", "companion", "partner", "family",
})

_REFLEXIVE_PRON_FEATURES: dict[str, dict[str, str]] = {
    "myself": {"Person": "1", "Number": "Sing", "Reflex": "Yes", "PronType": "Prs"},
    "yourself": {"Person": "2", "Number": "Sing", "Reflex": "Yes", "PronType": "Prs"},
    "himself": {"Person": "3", "Number": "Sing", "Gender": "Masc", "Reflex": "Yes", "PronType": "Prs"},
    "herself": {"Person": "3", "Number": "Sing", "Gender": "Fem", "Reflex": "Yes", "PronType": "Prs"},
    "itself": {"Person": "3", "Number": "Sing", "Gender": "Neut", "Reflex": "Yes", "PronType": "Prs"},
    "ourselves": {"Person": "1", "Number": "Plur", "Reflex": "Yes", "PronType": "Prs"},
    "yourselves": {"Person": "2", "Number": "Plur", "Reflex": "Yes", "PronType": "Prs"},
    "themselves": {"Person": "3", "Number": "Plur", "Reflex": "Yes", "PronType": "Prs"},
}

_REFLEXIVE_PRONS: frozenset[str] = frozenset(_REFLEXIVE_PRON_FEATURES.keys())

_WEATHER_VERBS: frozenset[str] = frozenset({
    "rain", "snow", "hail", "drizzle", "sleet", "thunder", "storm", "freeze",
})
_WEATHER_ADJS: frozenset[str] = frozenset({
    "cold", "hot", "warm", "sunny", "cloudy", "windy", "foggy", "rainy", "snowy",
})
_EVIDENTIAL_CUES: dict[str, str] = {
    "reportedly": "Rep",
    "allegedly": "Rep",
    "supposedly": "Rep",
    "apparently": "Inf",
    "evidently": "Inf",
    "clearly": "Inf",
    "seemingly": "Inf",
    "presumably": "Assum",
    "audibly": "NonVis",
}
_MIRATIVE_CUES: frozenset[str] = frozenset({"surprisingly", "unexpectedly"})
_HONORIFIC_CUES: frozenset[str] = frozenset({"please", "kindly", "sir", "madam", "majesty"})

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

_WH_LEMMAS: frozenset[str] = frozenset({
    "who", "what", "where", "when", "why", "how", "which", "whom", "whose",
})

_SUBORD_MARK_LEMMAS: frozenset[str] = frozenset({
    "that", "because", "if", "when", "although", "though", "while", "before", "after", "unless", "since",
})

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
    """Repair remaining English UD edge cases atop medium/transformer parses."""
    tokens = [copy.deepcopy(t) for t in parse.tokens]
    by_id = {t.token_id: t for t in tokens}

    # Rule R3: Promote root copula AUX ('is'/'was') to VERB so it maps to be|VERB
    for t in tokens:
        if t.dep_rel == "root" and t.upos == "AUX" and t.lemma == "be":
            t.upos = "VERB"

    # Normalise ADJ tagged with dep_rel=='compound' onto NOUN/PROPN heads (e.g. 'grey dog' in md) -> amod
    for t in tokens:
        if t.upos == "ADJ" and t.dep_rel == "compound" and t.head_id >= 0:
            h = by_id.get(t.head_id)
            if h is not None and h.upos in {"NOUN", "PROPN"}:
                t.dep_rel = "amod"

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

    # Reattach pre-possessor determiner attached directly to matrix noun ("a raven's wing")
    # onto an unmarked preceding singular NOUN/nmod:poss child when adjacent before it.
    for d in tokens:
        if d.dep_rel == "det" and d.lemma in {"a", "an", "the"} and d.head_id >= 0:
            p = by_id.get(d.head_id)
            if p is None or p.upos not in {"NOUN", "PROPN"}:
                continue
            cand_poss = next(
                (
                    h
                    for h in tokens
                    if h.head_id == p.token_id
                    and h.upos == "NOUN"
                    and h.dep_rel == "nmod:poss"
                    and h.features.get("Number", "Sing") != "Plur"
                    and d.token_id < h.token_id < p.token_id
                    and not any(
                        c.head_id == h.token_id and c.dep_rel in {"det", "nmod:poss"}
                        for c in tokens
                    )
                ),
                None,
            )
            if cand_poss is not None:
                d.head_id = cand_poss.token_id

    # Rule R8: Retag English months & weekdays marked PROPN to translatable NOUNs
    for t in tokens:
        if t.upos == "PROPN" and t.text.lower() in CALENDAR_NOUNS:
            t.upos = "NOUN"
            t.lemma = t.text.lower()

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

    # Rule R11a: Garden-path DET + ADJ + NOUN(verb) + NP ("The old man the boat.")
    # Supports both CNN parse shape (man=NOUN/root, boat=appos) and transformer shape (man=NOUN/nsubj, boat=NOUN/root).
    has_predicate = any(
        t.upos == "VERB" or (t.upos == "AUX" and t.lemma == "be") for t in tokens
    )
    if not has_predicate and len(tokens) >= 2 and "," not in parse.raw_text:
        root_cand = next((t for t in tokens if t.dep_rel == "root" or t.head_id < 0), None)
        repaired_garden_path = False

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
            if adj_subj is not None and obj_cand is not None and not has_mid_adp:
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
                repaired_garden_path = True

        if not repaired_garden_path and root_cand is not None and root_cand.upos == "NOUN":
            verb_subj = next(
                (
                    c
                    for c in tokens
                    if c.head_id == root_cand.token_id
                    and c.dep_rel == "nsubj"
                    and c.upos == "NOUN"
                    and c.token_id < root_cand.token_id
                    and _is_valid_english_verb_form(c.text)
                ),
                None,
            )
            if verb_subj is not None:
                adj_subj = next(
                    (
                        a
                        for a in tokens
                        if a.head_id == verb_subj.token_id
                        and a.dep_rel == "amod"
                        and a.upos == "ADJ"
                        and a.token_id < verb_subj.token_id
                    ),
                    None,
                )
                has_mid_adp = any(
                    t.upos == "ADP" and verb_subj.token_id < t.token_id < root_cand.token_id
                    for t in tokens
                )
                if adj_subj is not None and not has_mid_adp:
                    for d in tokens:
                        if (
                            d.head_id == verb_subj.token_id
                            and d.dep_rel == "det"
                            and d.token_id < adj_subj.token_id
                        ):
                            d.head_id = adj_subj.token_id
                    adj_subj.head_id = verb_subj.token_id
                    adj_subj.dep_rel = "nsubj"
                    adj_subj.features["Number"] = "Plur"
                    verb_subj.head_id = -1
                    verb_subj.dep_rel = "root"
                    verb_subj.upos = "VERB"
                    verb_subj.lemma = verb_subj.lemma.lower()
                    verb_subj.features = {
                        "Tense": "Pres",
                        "Person": "3",
                        "Number": "Plur",
                        "VerbForm": "Fin",
                    }
                    root_cand.head_id = verb_subj.token_id
                    root_cand.dep_rel = "obj"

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


def _has_syntactic_plural_cue(tok: RawUDToken, tokens: list[RawUDToken], by_id: dict[int, RawUDToken]) -> bool:
    """Detect syntactic plurality on invariable English nouns (e.g. 'two tressym', 'tressym are')."""
    if tok.features.get("Number") == "Plur":
        return True
    for child in tokens:
        if child.head_id != tok.token_id:
            continue
        c_low = child.text.lower()
        c_lem = child.lemma.lower()
        if child.dep_rel == "nummod" and c_low not in {"1", "one", "a", "an"} and c_lem not in {"1", "one", "a", "an"}:
            return True
        if child.dep_rel in {"det", "amod"} and c_low in {"these", "those", "many", "several", "both", "few", "all"}:
            return True
    if tok.dep_rel in {"nsubj", "nsubj:pass"} and tok.head_id >= 0:
        head_tok = by_id.get(tok.head_id)
        if head_tok is not None and (
            head_tok.features.get("Number") == "Plur" or head_tok.text.lower() in {"are", "were", "have"}
        ):
            return True
    return False


class MWENormaliser:
    """Transforms a RawUDParse into an abstract SentenceIR."""

    def normalise(
        self,
        parse: RawUDParse,
        custom_concepts: set[str] | None = None,
        custom_forms: dict[tuple[str, ...], tuple[str, UniversalPOS, dict[str, str], bool]] | None = None,
    ) -> SentenceIR:
        tokens = _repair_ud_parse(parse)
        by_id = {t.token_id: t for t in tokens}
        absorbed_ids: set[int] = set()
        merged_concepts: dict[int, tuple[str, str]] = {}
        extra_features: dict[int, dict[str, str]] = {}
        extra_underspecified: dict[int, list[str]] = {}
        pos_overrides: dict[int, UniversalPOS] = {}
        semantic_roles: dict[int, str] = {}
        reparent: dict[int, tuple[int, str]] = {}

        # 0. Multi-word registered exonyms / custom concepts & single-word custom PROPN / coined hints
        if custom_concepts or custom_forms:
            mw_by_len: dict[int, dict[tuple[str, ...], tuple[str, UniversalPOS, dict[str, str], bool]]] = {}
            single_propn: dict[str, str] = {}
            single_custom: dict[str, tuple[str, UniversalPOS, dict[str, str], bool]] = {}
            for cid in custom_concepts or ():
                if "|" not in cid:
                    continue
                raw_lemma, raw_pos = cid.split("|", 1)
                c_pos = raw_pos.upper()
                words = tuple(w.lower() for w in raw_lemma.replace("_", " ").split() if w)
                if len(words) >= 2:
                    if c_pos == "VERB" and len(words) == 2 and words in PHRASAL_VERBS:
                        continue
                    if c_pos in {"PROPN", "NOUN", "ADJ", "ADV", "VERB"}:
                        mw_by_len.setdefault(len(words), {})[words] = (cid, c_pos, {}, False)  # type: ignore[assignment]
                elif len(words) == 1 and c_pos == "PROPN":
                    single_propn.setdefault(words[0], cid)

            for w_tuple, entry in (custom_forms or {}).items():
                if not w_tuple:
                    continue
                if len(w_tuple) >= 2:
                    mw_by_len.setdefault(len(w_tuple), {})[w_tuple] = entry
                else:
                    single_custom[w_tuple[0]] = entry

            if mw_by_len:
                lengths = sorted(mw_by_len.keys(), reverse=True)
                i = 0
                while i < len(tokens):
                    if tokens[i].token_id in absorbed_ids:
                        i += 1
                        continue
                    matched_span = False
                    for span_len in lengths:
                        if i + span_len > len(tokens):
                            continue
                        span_toks = tokens[i : i + span_len]
                        if any(st.token_id in absorbed_ids for st in span_toks):
                            continue
                        key_low = tuple(st.text.lower() for st in span_toks)
                        hit = mw_by_len[span_len].get(key_low)
                        if hit is None:
                            continue
                        canon_cid, canon_pos, implied_feats, is_invar = hit
                        span_ids = {st.token_id for st in span_toks}
                        head_tok = next(
                            (st for st in span_toks if st.head_id not in span_ids),
                            span_toks[-1],
                        )
                        for st in span_toks:
                            if st.token_id != head_tok.token_id:
                                absorbed_ids.add(st.token_id)
                        for other in tokens:
                            if other.token_id not in span_ids and other.head_id in span_ids:
                                reparent[other.token_id] = (head_tok.token_id, other.dep_rel)
                        merged_concepts[head_tok.token_id] = (
                            canon_cid,
                            " ".join(st.text for st in span_toks),
                        )
                        pos_overrides[head_tok.token_id] = canon_pos
                        if implied_feats:
                            extra_features.setdefault(head_tok.token_id, {}).update(implied_feats)
                        if is_invar and _has_syntactic_plural_cue(head_tok, tokens, by_id):
                            extra_features.setdefault(head_tok.token_id, {})["Number"] = "Plur"
                        i += span_len
                        matched_span = True
                        break
                    if not matched_span:
                        i += 1

            if single_propn:
                for tok in tokens:
                    if tok.token_id in absorbed_ids or tok.token_id in merged_concepts:
                        continue
                    canon_cid = single_propn.get(tok.text.lower())
                    if canon_cid is not None and tok.upos in {"NOUN", "PROPN"}:
                        pos_overrides[tok.token_id] = "PROPN"
                        merged_concepts[tok.token_id] = (canon_cid, tok.text)

            if single_custom:
                for tok in tokens:
                    if tok.token_id in absorbed_ids or tok.token_id in merged_concepts:
                        continue
                    txt_low = tok.text.lower()
                    hit = single_custom.get(txt_low)
                    if hit is not None:
                        if tok.upos == "PROPN" and txt_low in single_propn:
                            continue
                        canon_cid, canon_pos, implied_feats, is_invar = hit
                        merged_concepts[tok.token_id] = (canon_cid, tok.text)
                        pos_overrides[tok.token_id] = canon_pos
                        if implied_feats:
                            extra_features.setdefault(tok.token_id, {}).update(implied_feats)
                        if is_invar and _has_syntactic_plural_cue(tok, tokens, by_id):
                            extra_features.setdefault(tok.token_id, {})["Number"] = "Plur"
                    elif tok.upos in {"NOUN", "PROPN", "VERB", "ADJ"}:
                        lem_hit = single_custom.get(tok.lemma.lower())
                        if lem_hit is not None:
                            if tok.upos == "PROPN" and tok.lemma.lower() in single_propn:
                                continue
                            canon_cid, canon_pos, _, _ = lem_hit
                            merged_concepts[tok.token_id] = (canon_cid, tok.text)
                            pos_overrides[tok.token_id] = canon_pos

        # 1. Idiom check: "kick the bucket" -> die|VERB
        lemmas_seq = [t.lemma for t in tokens]
        for i in range(len(tokens) - 2):
            if lemmas_seq[i : i + 3] == ["kick", "the", "bucket"]:
                merged_concepts[tokens[i].token_id] = ("die|VERB", "kick the bucket")
                absorbed_ids.add(tokens[i + 1].token_id)
                absorbed_ids.add(tokens[i + 2].token_id)

        # 1b. Reciprocal pronoun MWE collapse: "each other" / "one another" -> each_other|PRON (N1-2)
        for i in range(len(tokens) - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            if t1.token_id in absorbed_ids or t2.token_id in absorbed_ids:
                continue
            if (t1.text.lower(), t2.text.lower()) in {("each", "other"), ("one", "another")}:
                head_tok = t1 if t2.head_id == t1.token_id else t2
                dep_tok = t2 if head_tok.token_id == t1.token_id else t1
                absorbed_ids.add(dep_tok.token_id)
                for other in tokens:
                    if other.token_id not in {head_tok.token_id, dep_tok.token_id} and other.head_id == dep_tok.token_id:
                        reparent[other.token_id] = (head_tok.token_id, other.dep_rel)
                merged_concepts[head_tok.token_id] = (
                    "each_other|PRON",
                    f"{t1.text} {t2.text}",
                )
                pos_overrides[head_tok.token_id] = "PRON"
                extra_features.setdefault(head_tok.token_id, {}).update(
                    {"Recip": "Yes", "PronType": "Rcp", "Person": "3", "Number": "Plur"}
                )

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
                    ef["Aspect"] = "Prf"
                    if "Tense" not in ef and tok.features.get("VerbForm") != "Inf":
                        t_low = tok.text.lower()
                        aux_tense = tok.features.get("Tense")
                        if aux_tense in {"Pres", "Past"}:
                            ef["Tense"] = aux_tense
                        elif t_low == "had":
                            ef["Tense"] = "Past"
                        elif t_low in {"has", "have"}:
                            ef["Tense"] = "Pres"
                elif tok.lemma == "be":
                    if tok.dep_rel == "aux:pass":
                        ef["Voice"] = "Pass"
                    else:
                        ef["Aspect"] = "Prog"
                    if "Tense" not in ef and tok.features.get("VerbForm") not in {"Inf", "Part"}:
                        t_low = tok.text.lower()
                        aux_tense = tok.features.get("Tense")
                        if aux_tense in {"Pres", "Past"}:
                            ef["Tense"] = aux_tense
                        elif t_low in {"was", "were"}:
                            ef["Tense"] = "Past"
                        elif t_low in {"am", "is", "are"}:
                            ef["Tense"] = "Pres"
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

            elif tok.dep_rel == "cc" and tok.head_id >= 0:
                head_tok = tokens[tok.head_id]
                scope = "clause" if head_tok.upos in {"VERB", "AUX"} else "np"
                extra_features.setdefault(tok.token_id, {})["CoordScope"] = scope

            elif tok.dep_rel == "advmod" and tok.lemma.lower() in {"more", "most"} and tok.head_id >= 0:
                head_tok = tokens[tok.head_id]
                if head_tok.upos in {"ADJ", "ADV"}:
                    extra_features.setdefault(head_tok.token_id, {})["Degree"] = (
                        "Cmp" if tok.lemma.lower() == "more" else "Sup"
                    )
                    absorbed_ids.add(tok.token_id)

            elif tok.dep_rel in {"prep", "dative", "case"} and tok.head_id >= 0:
                if tok.lemma.lower() == "than":
                    pobjs = [c for c in tokens if c.head_id == tok.token_id and c.dep_rel == "pobj"]
                    if pobjs:
                        head_tok = tokens[tok.head_id]
                        for child in pobjs:
                            reparent[child.token_id] = (head_tok.token_id, "obl:cmp")
                            semantic_roles[child.token_id] = "Standard"
                            extra_features.setdefault(child.token_id, {})["Prep"] = "than"
                        absorbed_ids.add(tok.token_id)
                        continue
                # Two-word complex prepositions (out of, off of, up to, because of) (E2-5)
                if tok.token_id + 1 < len(tokens):
                    nxt_t = tokens[tok.token_id + 1]
                    pair_info = _TWO_WORD_PREPS.get((tok.lemma.lower(), nxt_t.lemma.lower()))
                    if pair_info is not None:
                        prep_tag, role_tag = pair_info
                        pobjs2 = [
                            c for c in tokens
                            if c.head_id in {tok.token_id, nxt_t.token_id} and c.dep_rel == "pobj"
                        ]
                        if pobjs2:
                            head_tok2 = tokens[tok.head_id]
                            for child2 in pobjs2:
                                reparent[child2.token_id] = (head_tok2.token_id, "obl")
                                semantic_roles[child2.token_id] = role_tag
                                extra_features.setdefault(child2.token_id, {})["Prep"] = prep_tag
                            absorbed_ids.add(tok.token_id)
                            absorbed_ids.add(nxt_t.token_id)
                            continue
                role = _PREP_ROLE_MAP.get(tok.lemma)
                if role:
                    # Find pobj under this prep
                    pobjs = [c for c in tokens if c.head_id == tok.token_id and c.dep_rel == "pobj"]
                    if pobjs:
                        head_tok = tokens[tok.head_id]
                        for child in pobjs:
                            low_child = child.text.lower()
                            eff_role = role
                            if tok.lemma == "with" and (
                                child.upos in {"PRON", "PROPN"}
                                or child.lemma.lower() in _ANIMATE_COMITATIVE_LEMMAS
                            ):
                                eff_role = "Comitative"
                            elif tok.lemma == "of" and head_tok.text.lower() in {"some", "part", "piece", "bit", "many", "few", "none"}:
                                eff_role = "Partitive"
                            if eff_role == "Possessor" and low_child in _POSS_PRON_MAP:
                                p_cid, p_feats, p_under = _POSS_PRON_MAP[low_child]
                                merged_concepts[child.token_id] = (p_cid, child.text)
                                pos_overrides[child.token_id] = "PRON"
                                ef = extra_features.setdefault(child.token_id, {})
                                ef.update(p_feats)
                                ef["PossForm"] = "Analytic"
                                if p_under:
                                    extra_underspecified[child.token_id] = p_under
                                reparent[child.token_id] = (tok.head_id, "nmod:poss")
                            elif eff_role == "Possessor" and head_tok.upos in {"NOUN", "PROPN"}:
                                extra_features.setdefault(child.token_id, {})["PossForm"] = "Analytic"
                                reparent[child.token_id] = (tok.head_id, "nmod:poss")
                            else:
                                reparent[child.token_id] = (
                                    tok.head_id,
                                    "iobj" if eff_role in {"Recipient", "Beneficiary"} else "obl",
                                )
                            semantic_roles[child.token_id] = eff_role
                            extra_features.setdefault(child.token_id, {})["Prep"] = tok.lemma
                        absorbed_ids.add(tok.token_id)
                    else:
                        semantic_roles[tok.head_id] = role
                        extra_features.setdefault(tok.head_id, {})["Prep"] = tok.lemma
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

            # Mark reflexive object pronouns explicitly (C1-5, N1-2)
            refl_feats = _REFLEXIVE_PRON_FEATURES.get(t.text.lower())
            if refl_feats is not None and t.token_id not in merged_concepts:
                feats.update(refl_feats)

            # Canonicalise concept ID (mapping US spellings onto British canonical concepts)
            norm_lemma = _normalise_to_uk_lemma(t.lemma)
            eff_pos: UniversalPOS = pos_overrides.get(t.token_id, t.upos)
            under = list(extra_underspecified.get(t.token_id, t.underspecified_features))
            if t.token_id in merged_concepts:
                cid, span = merged_concepts[t.token_id]
                pos = eff_pos if t.token_id in pos_overrides else "VERB"
            elif refl_feats is not None:
                eff_pos = "PRON"
                cid = "self|PRON"
                span = t.text
                pos = "PRON"
                if t.text.lower() == "yourself":
                    under = [u for u in under if u != "Number"]
                elif t.text.lower() == "ourselves" and "Clusivity" not in under:
                    under.append("Clusivity")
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

            propn_lit: str | None = None
            if eff_pos == "PROPN":
                propn_lit = (
                    cid.split("|", 1)[0].replace("_", " ")
                    if t.token_id in merged_concepts
                    else t.text
                )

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
                    proper_noun_literal=propn_lit,
                )
            )

        # Clause-level mood, question_type, imperative, prohibitive, dummy & coref detection (C1-5, E1-6, N2-4, N2-8)
        root_ir = next((tk for tk in ir_tokens if tk.token_id == root_id), None)
        if root_ir is not None:
            r_lem = root_ir.concept_id.split("|", 1)[0].lower()
            is_weather_pred = r_lem in _WEATHER_VERBS or (
                r_lem == "be"
                and any(
                    tk.head_id == root_id
                    and tk.dep_rel in {"acomp", "attr"}
                    and tk.concept_id.split("|", 1)[0].lower() in _WEATHER_ADJS
                    for tk in ir_tokens
                )
            )
            has_attr_or_nsubj_after = any(
                tk.head_id == root_id
                and tk.dep_rel in {"attr", "nsubj"}
                and tk.concept_id != "there|ADV"
                and tk.token_id > root_id
                for tk in ir_tokens
            )
            for tk in ir_tokens:
                lem_low = tk.concept_id.split("|", 1)[0].lower()
                if is_weather_pred and tk.dep_rel == "nsubj" and tk.concept_id == "it|PRON":
                    tk.features["Dummy"] = "Yes"
                if tk.dep_rel == "expl" or (
                    r_lem == "be"
                    and lem_low == "there"
                    and tk.head_id == root_id
                    and has_attr_or_nsubj_after
                ):
                    tk.dep_rel = "expl"
                    tk.features["Dummy"] = "Yes"
                if tk.head_id == root_id and lem_low in _EVIDENTIAL_CUES:
                    root_ir.features.setdefault("EvidentCue", _EVIDENTIAL_CUES[lem_low])
                elif tk.head_id == root_id and lem_low in _MIRATIVE_CUES:
                    root_ir.features.setdefault("MirativeCue", "Yes")
                elif lem_low in _HONORIFIC_CUES:
                    root_ir.features.setdefault("PoliteCue", "Form")

        # Simple coreference grouping across clause subjects for switch-reference / SVCs (N2-4)
        subj_groups: dict[str, str] = {}
        grp_counter = 0
        for tk in ir_tokens:
            if tk.dep_rel in {"nsubj", "nsubj:pass"} and not tk.features.get("Dummy"):
                key = tk.concept_id.lower()
                if key not in subj_groups:
                    grp_counter += 1
                    subj_groups[key] = f"g{grp_counter}"
                tk.coref_group = subj_groups[key]

        eff_sentence_type = parse.sentence_type
        question_type: str = "none"
        is_prohibitive = False
        if root_ir is not None and root_ir.pos == "VERB":
            if parse.punctuation == "?" or parse.sentence_type == "interrogative":
                root_ir.features.setdefault("Mood", "Int")
                has_wh = any(
                    tk.features.get("PronType") == "Int"
                    or tk.concept_id.split("|", 1)[0].lower() in _WH_LEMMAS
                    for tk in ir_tokens
                )
                question_type = "wh" if has_wh else "polar"
                eff_sentence_type = "interrogative"
            elif (
                any(
                    tk.head_id == root_id and tk.dep_rel == "aux" and tk.concept_id == "would|AUX"
                    for tk in ir_tokens
                )
                and "Mood" not in root_ir.features
            ):
                root_ir.features["Mood"] = "Cond"
            elif (
                not any(tk.head_id == root_id and tk.dep_rel in {"nsubj", "nsubj:pass"} for tk in ir_tokens)
                and root_ir.features.get("VerbForm") == "Inf"
                and (
                    parse.punctuation == "!"
                    or any(
                        tk.head_id == root_id and tk.dep_rel in {"obj", "iobj", "obl", "advmod", "acomp"}
                        for tk in ir_tokens
                    )
                )
            ):
                root_ir.features["Mood"] = "Imp"
                root_ir.features.setdefault("Person", "2")
                root_ir.features.setdefault("Number", "Sing")
                eff_sentence_type = "imperative"
                if root_ir.features.get("Polarity") == "Neg":
                    is_prohibitive = True

        return SentenceIR(
            tokens=ir_tokens,
            root_id=root_id,
            sentence_type=eff_sentence_type,  # type: ignore[arg-type]
            question_type=question_type,  # type: ignore[arg-type]
            is_prohibitive=is_prohibitive,
            punctuation=parse.punctuation,
            raw_text=parse.raw_text,
        )
