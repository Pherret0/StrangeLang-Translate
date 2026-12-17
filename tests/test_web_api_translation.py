"""End-to-end FastAPI HTTP translation, ambiguity review, register, IPA, and file upload tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from strangelang_translator.web.app import create_app
from strangelang_translator.web.config import TranslatorWebConfig

_FIXTURE_SLANG = Path(__file__).resolve().parent / "fixtures" / "kesh_family.slang"


def _build_family_slang(tmp_path: Path, out_path: Path) -> Path:
    return Path(shutil.copy2(_FIXTURE_SLANG, out_path))


def test_web_api_translation_ipa_ambiguity_propn_and_file_upload(tmp_path: Path):
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    _build_family_slang(tmp_path, packs_dir / "kesh.slang")

    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=tmp_path / "cache",
        enable_live_kaikki=False,
    )
    client = TestClient(create_app(cfg))

    # 1. Health & pack discovery
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["server_packs_loaded"] == 1

    plist = client.get("/api/packs").json()["packs"]
    assert len(plist) == 1
    assert plist[0]["pack_id"] == "srv:kesh"
    assert plist[0]["dataset_licence_policy"] == "permissive_only"
    lang_ids = {l["node_id"] for l in plist[0]["languages"]}
    assert {"proto", "coastal"} <= lang_ids

    # 2. Optional IPA off vs on, and ZERO gloss key ever returned
    r_no_ipa = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "english",
            "target_lang": "coastal",
            "text": "The dog sees the water.",
            "include_ipa": False,
        },
    )
    assert r_no_ipa.status_code == 200
    b1 = r_no_ipa.json()
    assert b1["text"]
    assert b1["ipa"] is None
    assert "gloss" not in b1

    r_with_ipa = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "english",
            "target_lang": "coastal",
            "text": "The dog sees the water.",
            "include_ipa": True,
        },
    )
    assert r_with_ipa.status_code == 200
    b2 = r_with_ipa.json()
    assert b2["ipa"]
    assert "gloss" not in b2

    # 3. Conlang -> Conlang & Conlang -> English with interactive ambiguity prompt
    r_c2c = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "proto",
            "target_lang": "coastal",
            "text": "kano vidi tana.",
            "disambiguation_mode": "interactive",
            "include_ipa": True,
        },
    )
    assert r_c2c.status_code == 200
    c2c_body = r_c2c.json()
    # Proto-Kesh lacks articles, so translating to articleless coastal or English surfaces prompts cleanly
    r_c2e = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "proto",
            "target_lang": "english",
            "text": "kano vidi tana.",
            "disambiguation_mode": "interactive",
        },
    )
    assert r_c2e.status_code == 200
    c2e_body = r_c2e.json()
    assert c2e_body["status"] == "needs_disambiguation"
    assert c2e_body["unresolved_prompts"]

    tags = {p["prompt_id"]: p["options"][0]["option_id"] for p in c2e_body["unresolved_prompts"]}
    r_c2e_done = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "proto",
            "target_lang": "english",
            "text": "kano vidi tana.",
            "disambiguation_mode": "interactive",
            "manual_tags": tags,
        },
    )
    assert r_c2e_done.status_code == 200
    assert r_c2e_done.json()["status"] == "complete"

    # 4. Register switch uses formal lexeme when requested
    r_form = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:kesh",
            "source_lang": "english",
            "target_lang": "proto",
            "text": "The dog sees the water.",
            "register": "formal",
            "include_ipa": True,
        },
    )
    assert r_form.status_code == 200
    assert "kari" in r_form.json()["text"].lower()

    # 5. Plain-text file upload
    r_file = client.post(
        "/api/translate/file",
        data={
            "pack_id": "srv:kesh",
            "source_lang": "english",
            "target_lang": "coastal",
            "include_ipa": "true",
            "manual_tags_json": json.dumps({}),
        },
        files={"file": ("passage.txt", b"The dog runs.\n\nThe fire burns.", "text/plain")},
    )
    assert r_file.status_code == 200
    fb = r_file.json()
    assert fb["paragraph_count"] == 2
    assert fb["sentence_count"] == 2
    assert fb["ipa"]
    assert fb["filename"] == "passage.txt"
    assert "gloss" not in fb

    # 6. /api/config exposes active parser model & backend (defaulting to en_core_web_md)
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_json = r_cfg.json()
    assert cfg_json["parser_model"] == "en_core_web_md"
    assert cfg_json["parser_backend"] == "cpu"
