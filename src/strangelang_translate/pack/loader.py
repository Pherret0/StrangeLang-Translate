"""Immutable .slang bundle runtime loader (zero Python code execution, zip-bomb hardened)."""

from __future__ import annotations

import hashlib
import io
import json
import posixpath
import zipfile
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from strangelang_translate.models.state import LanguageState
from strangelang_translate.runtime.domains import DomainResolver
from strangelang_translate.runtime.lexicon_cache import PronunciationResolver
from strangelang_translate.runtime.oov_eval import ProbabilisticOOVRoute
from strangelang_translate.translation.analyser import ReverseIndex
from strangelang_translate.translation.pipeline import TranslationService

OOVMode = Literal["borrow", "flag", "synthesise"]
DatasetLicencePolicy = Literal["allow_sharealike", "permissive_only"]
DEFAULT_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024


class SecurityError(RuntimeError):
    """Raised if a .slang archive violates the read-only declarative-only security contract."""


class SlangManifest(BaseModel):
    """Metadata and SHA-256 integrity manifest stored inside a .slang archive."""

    format_version: str = "1.0"
    family_name: str
    root_node_id: str
    languages: list[str] = Field(default_factory=list)
    oov_policies: dict[str, tuple[OOVMode, str]] = Field(default_factory=dict)
    oov_domain_donors: dict[str, dict[str, str]] = Field(default_factory=dict)
    oov_probabilistic_routes: dict[str, list[ProbabilisticOOVRoute]] = Field(default_factory=dict)
    external_donors: list[str] = Field(default_factory=list)
    pinned_domains: dict[str, list[str]] = Field(default_factory=dict)
    dataset_licence_policy: DatasetLicencePolicy = "allow_sharealike"
    datasets_used: list[dict[str, str]] = Field(default_factory=list)
    licence_notice: str = ""
    checksums: dict[str, str] = Field(default_factory=dict)


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    member: str,
    remaining_budget: int,
    label: str,
) -> bytes:
    """Stream-read a ZIP member while enforcing actual byte limits against spoofed headers."""
    chunks: list[bytes] = []
    total = 0
    with zf.open(member, "r") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > remaining_budget:
                raise SecurityError(
                    f".slang archive '{label}' exceeds maximum decompressed size limit."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _validate_member_name(member: str, label: str) -> None:
    if member.endswith(".py"):
        raise SecurityError(f"Forbidden .py file inside .slang bundle '{label}': {member}")
    if member.startswith(("/", "\\")) or ":" in member.split("/", 1)[0]:
        raise SecurityError(f"Unsafe absolute path in .slang bundle '{label}': {member}")
    norm = posixpath.normpath(member.replace("\\", "/"))
    if norm == ".." or norm.startswith("../"):
        raise SecurityError(f"Unsafe path traversal in .slang bundle '{label}': {member}")


class CompiledSlangBundle:
    """Loaded read-only .slang bundle ready for fast runtime translation."""

    def __init__(
        self,
        manifest: SlangManifest,
        languages: dict[str, LanguageState],
        reverse_indexes: dict[str, ReverseIndex],
        oov_chains: dict[str, list[str]],
        extra_donors: dict[str, LanguageState] | None = None,
    ) -> None:
        self.manifest = manifest
        self.languages = languages
        self.reverse_indexes = reverse_indexes
        self.oov_chains = oov_chains
        self.extra_donors = extra_donors or {}

    @classmethod
    def _load_zipfile(
        cls,
        zf: zipfile.ZipFile,
        label: str,
        max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    ) -> CompiledSlangBundle:
        infos = zf.infolist()
        declared_total = sum(max(0, info.file_size) for info in infos)
        if declared_total > max_uncompressed_bytes:
            raise SecurityError(
                f".slang archive '{label}' declared decompressed size ({declared_total} bytes) "
                f"exceeds limit ({max_uncompressed_bytes} bytes)."
            )

        names = set(zf.namelist())
        for member in names:
            _validate_member_name(member, label)

        budget = max_uncompressed_bytes

        def _read(member: str) -> bytes:
            nonlocal budget
            data = _read_zip_member_bounded(zf, member, budget, label)
            budget -= len(data)
            return data

        if "manifest.json" not in names:
            raise ValueError(f"Missing manifest.json inside .slang bundle '{label}'.")

        manifest = SlangManifest.model_validate_json(_read("manifest.json").decode("utf-8"))
        cached_members: dict[str, bytes] = {}
        for member, expected_sha in manifest.checksums.items():
            if member not in names:
                raise ValueError(f"Manifest member '{member}' missing inside '{label}'.")
            raw_m = _read(member)
            actual_sha = hashlib.sha256(raw_m).hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for '{member}' inside '{label}': "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            cached_members[member] = raw_m

        def _get(member: str) -> bytes:
            if member in cached_members:
                return cached_members[member]
            return _read(member)

        languages: dict[str, LanguageState] = {}
        reverse_indexes: dict[str, ReverseIndex] = {}
        oov_chains: dict[str, list[str]] = {}
        for nid in manifest.languages:
            languages[nid] = LanguageState.model_validate_json(
                _get(f"languages/{nid}.json").decode("utf-8")
            )
            reverse_indexes[nid] = ReverseIndex.model_validate_json(
                _get(f"indexes/{nid}_reverse.json").decode("utf-8")
            )
            oov_chains[nid] = json.loads(
                _get(f"oov_chains/{nid}.json").decode("utf-8")
            )
        extra_donors: dict[str, LanguageState] = {}
        for ext_key in manifest.external_donors:
            ext_member = f"external_donors/{ext_key}.json"
            if ext_member in names:
                extra_donors[ext_key] = LanguageState.model_validate_json(
                    _get(ext_member).decode("utf-8")
                )
        return cls(manifest, languages, reverse_indexes, oov_chains, extra_donors=extra_donors)

    @classmethod
    def load(
        cls,
        pack_path: Path,
        *,
        max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    ) -> CompiledSlangBundle:
        pack_path = Path(pack_path)
        with zipfile.ZipFile(pack_path, "r") as zf:
            return cls._load_zipfile(zf, str(pack_path), max_uncompressed_bytes=max_uncompressed_bytes)

    @classmethod
    def load_bytes(
        cls,
        raw_bytes: bytes,
        *,
        label: str = "uploaded.slang",
        max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    ) -> CompiledSlangBundle:
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            return cls._load_zipfile(zf, label, max_uncompressed_bytes=max_uncompressed_bytes)

    def create_translation_service(
        self,
        parser_name: str = "spacy",
        parser_model: str | None = None,
        trf_backend: str = "auto",
        domain_resolver: DomainResolver | None = None,
        pronunciation_resolver: PronunciationResolver | None = None,
        kaikki_offline_db: Path | None = None,
        allow_live_kaikki: bool = True,
        kaikki_rate_limiter: Callable[[str], tuple[bool, str | None]] | None = None,
        cache_dir: Path | None = None,
        allow_network: bool = True,
    ) -> TranslationService:
        resolver = domain_resolver or DomainResolver(
            pinned_overrides=self.manifest.pinned_domains,
            pin_resolved=False,
            allow_network=False,
            cache_dir=cache_dir,
        )
        pron_res = pronunciation_resolver or PronunciationResolver(
            licence_policy=self.manifest.dataset_licence_policy,
            cache_dir=cache_dir,
            allow_network=allow_network,
            kaikki_offline_db=kaikki_offline_db,
            allow_live_kaikki=allow_live_kaikki,
            kaikki_rate_limiter=kaikki_rate_limiter,
        )
        return TranslationService(
            languages=self.languages,
            reverse_indexes=self.reverse_indexes,
            declarative_oov_chains=self.oov_chains,
            oov_policies=self.manifest.oov_policies,
            oov_domain_donors=self.manifest.oov_domain_donors,
            oov_probabilistic_routes=self.manifest.oov_probabilistic_routes,
            extra_donors=self.extra_donors,
            internal_node_ids=list(self.languages.keys()),
            dataset_licence_policy=self.manifest.dataset_licence_policy,
            domain_resolver=resolver,
            pronunciation_resolver=pron_res,
            parser_name=parser_name,
            parser_model=parser_model,
            trf_backend=trf_backend,
        )
