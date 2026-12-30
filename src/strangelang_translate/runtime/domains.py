"""Read-only WOLD semantic domain ontology and offline XWND lookup for runtime translation."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Protocol

from strangelang_translate.models.lexicon import Lexeme, UniversalPOS

_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "semantic_domains.json"

CANONICAL_DOMAINS: tuple[str, ...] = (
    "core_body",
    "kinship",
    "nature",
    "warfare",
    "governance_law",
    "religion",
    "trade_economy",
    "cuisine_agriculture",
    "maritime",
    "arts_scholarship",
    "craft_tech",
    "calendar_time",
    "emotion_cognition",
    "action_motion",
    "function_grammar",
)

_CLOSED_CLASS_POS: set[UniversalPOS] = {
    "PRON",
    "DET",
    "ADP",
    "AUX",
    "CCONJ",
    "SCONJ",
    "PART",
    "NUM",
    "PROPN",
    "INTJ",
}


class ExternalDomainLookupProtocol(Protocol):
    """Protocol for pluggable external lexical-domain lookup sources (e.g. XWND)."""

    def lookup(self, concept_id: str) -> list[str]:
        """Return canonical StrangeLang domain IDs for *concept_id* (empty list if unknown)."""


@lru_cache(maxsize=1)
def load_semantic_domains_data() -> dict[str, Any]:
    """Load and cache the bundled WOLD-inspired domain ontology and XWND map."""
    return json.loads(_DATA_PATH.read_text(encoding="utf-8"))


def _normalise_xwnd_tags(raw_tags: list[str], xwnd_to_wold: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    valid = set(CANONICAL_DOMAINS)
    for tag in raw_tags:
        clean = re.sub(r"[^a-z0-9_]+", "_", tag.strip().lower()).strip("_")
        if not clean:
            continue
        mapped = [clean] if clean in valid else xwnd_to_wold.get(clean, [])
        for dom in mapped:
            if dom in valid and dom not in out:
                out.append(dom)
    return out


class XWNDFileLookup:
    """Offline lookup against a local XWND / WordNet-Domains file (.json, .tsv, .txt, or .xml)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        data = load_semantic_domains_data()
        self._xwnd_to_wold: dict[str, list[str]] = data.get("xwnd_to_wold", {})
        self._index: dict[str, list[str]] = {}
        self._load()

    def _add_entry(self, key: str, tags: list[str]) -> None:
        norm_key = key.strip().lower().replace(" ", "_")
        if not norm_key:
            return
        mapped = _normalise_xwnd_tags(tags, self._xwnd_to_wold)
        if not mapped:
            return
        bucket = self._index.setdefault(norm_key, [])
        for d in mapped:
            if d not in bucket:
                bucket.append(d)

    def _load(self) -> None:
        if not self.path.exists():
            return
        suffix = self.path.suffix.lower()
        raw_text = self.path.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(raw_text)
            if isinstance(payload, dict):
                for k, v in payload.items():
                    tags = [v] if isinstance(v, str) else list(v)
                    self._add_entry(k, tags)
        elif suffix == ".xml":
            root = ET.fromstring(raw_text)
            for elem in root.iter():
                lemma = elem.attrib.get("lemma") or elem.attrib.get("word") or elem.attrib.get("concept")
                dom_attr = elem.attrib.get("domain") or elem.attrib.get("domains") or ""
                if lemma and dom_attr:
                    self._add_entry(lemma, re.split(r"[,\s;]+", dom_attr))
        else:
            for line in raw_text.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if "\t" in stripped:
                    parts = stripped.split("\t")
                    lemma = parts[0]
                    dom_tokens = re.split(r"[,\s;]+", " ".join(parts[1:]))
                    self._add_entry(lemma, [t for t in dom_tokens if not re.match(r"^\d+(\.\d+)?$", t)])
                else:
                    parts = stripped.split()
                    if len(parts) >= 2:
                        self._add_entry(parts[0], parts[1:])

    def lookup(self, concept_id: str) -> list[str]:
        cid = concept_id.strip().lower()
        lemma = cid.split("|", 1)[0]
        return list(self._index.get(cid) or self._index.get(lemma) or [])


class HeuristicOfflineDomainLookup:
    """Lightweight offline keyword fallback for common cultural OOV stems when XWND is absent."""

    _KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("warfare", ("catapult", "trebuchet", "cannon", "siege", "armour", "armor", "bastion", "fortress", "duel", "marshal", "general", "colonel", "admiral", "regiment", "battalion", "cavalry", "infantry", "dagger", "lance", "arrow", "slash", "ambush", "garrison")),
        ("maritime", ("supercargo", "anchor", "frigate", "galleon", "schooner", "mast", "rigging", "helm", "rudder", "cargo", "quay", "wharf", "pier", "voyage", "sailor", "mariner", "seaman", "mate", "crew", "cabin", "hull", "prow", "stern", "keel", "cape", "compass", "tide")),
        ("governance_law", ("chancellor", "parliament", "senate", "tribunal", "verdict", "statute", "decree", "treaty", "sovereign", "monarch", "emperor", "duke", "baron", "count", "minister", "governor", "magistrate", "bailiff", "herald", "charter", "taxes", "tax")),
        ("religion", ("cathedral", "chapel", "abbey", "monastery", "bishop", "cardinal", "pope", "deacon", "psalm", "hymn", "liturgy", "altar", "relic", "sacred", "blessed", "oracle", "shrine", "saint", "hermit")),
        ("trade_economy", ("merchant", "tariff", "customs", "ledger", "invoice", "mortgage", "banker", "currency", "coinage", "contract", "guild", "commerce", "cargo", "freight", "broker", "profit", "interest", "auction", "warehouse")),
        ("cuisine_agriculture", ("beef", "pork", "mutton", "venison", "veal", "poultry", "banquet", "feast", "roast", "stew", "pastry", "cheese", "butter", "orchard", "pasture", "furrow", "sickle", "mill", "tavern", "wine")),
        ("arts_scholarship", ("philosophy", "theorem", "alchemy", "astronomy", "geometry", "chronicle", "manuscript", "parchment", "library", "grammar", "rhetoric", "sonnet", "symphony", "treatise", "physician", "surgeon", "journal", "telegram")),
        ("craft_tech", ("lantern", "forging", "smithy", "mason", "archway", "carriage", "engine", "turbine", "submarine", "railway", "compass", "clockwork", "loom", "chisel", "anvil")),
    )

    def lookup(self, concept_id: str) -> list[str]:
        lemma = concept_id.split("|", 1)[0].lower()
        words = set(lemma.split("_")) | {lemma}
        matched: list[str] = []
        for dom, stems in self._KEYWORDS:
            if any(w == st or (len(st) >= 5 and w.startswith(st)) for w in words for st in stems):
                matched.append(dom)
        return matched


class DomainResolver:
    """Resolves canonical semantic domains with optional pinning callback for authoring tools."""

    def __init__(
        self,
        project_dir: Path | None = None,
        xwnd_path: Path | None = None,
        pinned_overrides: dict[str, list[str]] | None = None,
        allow_heuristic_fallback: bool = True,
        pin_resolved: bool = True,
        allow_network: bool = True,
        cache_dir: Path | None = None,
        pin_callback: Callable[[str, list[str], str], None] | None = None,
    ) -> None:
        from strangelang_translate.runtime.lexicon_cache import CachedXWNDLookup

        self.project_dir = Path(project_dir) if project_dir is not None else None
        self.pin_resolved = pin_resolved
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self._pin_callback = pin_callback
        self.warnings: list[str] = []
        self._warned_concepts: set[str] = set()
        data = load_semantic_domains_data()
        self._bundled_concepts: dict[str, list[str]] = data.get("concepts", {})
        self._pinned: dict[str, list[str]] = dict(pinned_overrides or {})
        self._xwnd: XWNDFileLookup | None = (
            XWNDFileLookup(xwnd_path) if xwnd_path is not None and Path(xwnd_path).exists() else None
        )
        self._cached_xwnd = CachedXWNDLookup(
            xwnd_to_wold=data.get("xwnd_to_wold", {}),
            valid_domains=set(CANONICAL_DOMAINS),
            cache_dir=cache_dir,
            allow_network=allow_network,
        )
        self._heuristic = HeuristicOfflineDomainLookup()

    def all_pinned(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._pinned.items()}

    def resolve(self, concept_id: str, lexeme: Lexeme | None = None) -> list[str]:
        if lexeme is not None and lexeme.domains:
            return [d for d in lexeme.domains if d in CANONICAL_DOMAINS]

        if concept_id in self._pinned:
            return list(self._pinned[concept_id])

        if concept_id in self._bundled_concepts:
            return list(self._bundled_concepts[concept_id])

        if self._xwnd is not None:
            hits = self._xwnd.lookup(concept_id)
            if hits:
                self._pinned[concept_id] = list(hits)
                if self.pin_resolved and self._pin_callback is not None:
                    self._pin_callback(concept_id, hits, "xwnd")
                return hits

        cached_hits = self._cached_xwnd.lookup(concept_id)
        if cached_hits:
            self._pinned[concept_id] = list(cached_hits)
            if self.pin_resolved and self._pin_callback is not None:
                self._pin_callback(concept_id, cached_hits, "xwnd_cached")
            return cached_hits

        if self.allow_heuristic_fallback:
            hits = self._heuristic.lookup(concept_id)
            if hits:
                self._pinned[concept_id] = list(hits)
                if self.pin_resolved and self._pin_callback is not None:
                    self._pin_callback(concept_id, hits, "offline_heuristic")
                if concept_id not in self._warned_concepts:
                    self._warned_concepts.add(concept_id)
                    if len(self.warnings) < 200:
                        self.warnings.append(
                            f"Used offline heuristic semantic-domain fallback for '{concept_id}' -> {hits} "
                            f"(curated XWND cache unavailable or missing concept)."
                        )
                return hits

        pos = lexeme.pos if lexeme is not None else (
            concept_id.split("|", 1)[1] if "|" in concept_id else ""
        )
        if pos in _CLOSED_CLASS_POS:
            return ["function_grammar"]
        return []
