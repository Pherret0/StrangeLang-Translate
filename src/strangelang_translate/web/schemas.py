"""Pydantic HTTP request/response schemas for the standalone StrangeLang Translate (no gloss)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from strangelang_translate.models.lexicon import LexicalRegister
from strangelang_translate.pack.loader import DatasetLicencePolicy
from strangelang_translate.translation.disambiguation import AmbiguityPrompt


class TranslateCapabilitiesResponse(BaseModel):
    allow_pack_upload: bool
    max_text_chars: int
    max_file_upload_mb: int
    max_pack_upload_mb: int
    pack_idle_ttl_seconds: int
    kaikki_offline_mounted: bool
    live_kaikki_enabled: bool
    parser_model: str = "en_core_web_md"
    parser_backend: str = "cpu"
    local_desktop_mode: bool = False
    nvidia_gpu_detected: bool = False
    kaikki_offline_path: str | None = None
    kaikki_entry_count: int | None = None
    check_for_updates: bool = True
    ipa_ui_font: Literal["andika", "gentium", "system"] = "andika"
    ipa_readout_font: Literal["gentium", "andika", "system"] = "gentium"
    show_advanced_typology: bool = False
    enable_extipa: bool = False
    enable_para_ipa: bool = False
    show_rare_typology: bool = False
    enable_xsampa_input: bool = False


class LanguageSummary(BaseModel):
    node_id: str
    name: str
    registers: list[LexicalRegister] = Field(default_factory=lambda: ["neutral"])


class PackSummary(BaseModel):
    pack_id: str
    source: Literal["server", "ephemeral", "local"]
    filename: str
    source_path: str | None = None
    family_name: str
    root_node_id: str
    languages: list[LanguageSummary] = Field(default_factory=list)
    dataset_licence_policy: DatasetLicencePolicy
    licence_notice: str
    datasets_used: list[dict[str, str]] = Field(default_factory=list)


class OpenLocalPackRequest(BaseModel):
    path: str


class SelectParserRequest(BaseModel):
    model_id: str
    backend: str = "auto"


class InstallParserRequest(BaseModel):
    model_id: str
    use_cuda: bool = False


class OfflineDictMountRequest(BaseModel):
    path: str


class OfflineDictBuildRequest(BaseModel):
    input_path: str
    output_path: str | None = None


class UpdatePreferenceRequest(BaseModel):
    check_for_updates: bool | None = None
    dismissed_update_version: str | None = None
    ipa_ui_font: Literal["andika", "gentium", "system"] | None = None
    ipa_readout_font: Literal["gentium", "andika", "system"] | None = None
    show_advanced_typology: bool | None = None
    enable_extipa: bool | None = None
    enable_para_ipa: bool | None = None
    show_rare_typology: bool | None = None
    enable_xsampa_input: bool | None = None


class PacksListResponse(BaseModel):
    packs: list[PackSummary] = Field(default_factory=list)


class TranslateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    pack_id: str
    source_lang: str
    target_lang: str
    text: str
    target_register: LexicalRegister | None = Field(default=None, alias="register")
    disambiguation_mode: Literal["auto_review", "interactive"] = "auto_review"
    manual_tags: dict[str, str] = Field(default_factory=dict)
    include_ipa: bool = False

    @field_validator("target_register", mode="before")
    @classmethod
    def _alias_informal_to_colloquial(cls, value: object) -> object:
        if isinstance(value, str) and value.strip().lower() == "informal":
            return "colloquial"
        return value


class TranslateResponse(BaseModel):
    status: Literal["complete", "needs_disambiguation"] = "complete"
    text: str = ""
    ipa: str | None = None
    unresolved_prompts: list[AmbiguityPrompt] = Field(default_factory=list)
    applied_tags: dict[str, str] = Field(default_factory=dict)
    oov_borrowings: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rate_limit_notice: str | None = None
    rate_limited_words: list[str] = Field(default_factory=list)
    sentence_count: int = 1
    paragraph_count: int = 1
    filename: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    server_packs_loaded: int
