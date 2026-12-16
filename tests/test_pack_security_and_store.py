"""Security, zip-bomb, ephemeral RAM pack TTL/LRU, and cross-session isolation tests."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from strangelang_translator.web.app import create_app
from strangelang_translator.web.config import TranslatorWebConfig
from strangelang_translator.web.pack_store import PackStore

_FIXTURE_SLANG = Path(__file__).resolve().parent / "fixtures" / "kesh_family.slang"


def _build_valid_slang_bytes(tmp_path: Path, name: str = "ValidPack") -> bytes:
    return _FIXTURE_SLANG.read_bytes()


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k, v in entries.items():
            zf.writestr(k, v)
    return buf.getvalue()


def test_pack_upload_rejects_python_traversal_and_zip_bombs(tmp_path: Path):
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=tmp_path / "cache",
        max_pack_upload_mb=2,
        max_pack_uncompressed_mb=10,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Wrong extension rejected
    r_ext = client.post(
        "/api/packs/upload",
        files={"file": ("evil.zip", b"not_slang", "application/octet-stream")},
    )
    assert r_ext.status_code == 400
    assert r_ext.json()["detail"]["code"] == "invalid_extension"

    # 2. Embedded .py rejected
    py_slang = _make_zip_bytes({"manifest.json": b"{}", "evil.py": b"import os\n"})
    r_py = client.post(
        "/api/packs/upload",
        files={"file": ("evil.slang", py_slang, "application/octet-stream")},
    )
    assert r_py.status_code == 400
    assert r_py.json()["detail"]["code"] == "security_violation"

    # 3. Path traversal member rejected
    trav_slang = _make_zip_bytes({"../../etc/passwd": b"root", "manifest.json": b"{}"})
    r_trav = client.post(
        "/api/packs/upload",
        files={"file": ("trav.slang", trav_slang, "application/octet-stream")},
    )
    assert r_trav.status_code == 400
    assert r_trav.json()["detail"]["code"] == "security_violation"

    # 4. Highly compressible zip bomb (> 10 MB uncompressed in < 30 KB compressed) rejected!
    bomb_slang = _make_zip_bytes({"manifest.json": b"{}", "bomb.json": b"A" * (12_000_000)})
    assert len(bomb_slang) < 50_000
    r_bomb = client.post(
        "/api/packs/upload",
        files={"file": ("bomb.slang", bomb_slang, "application/octet-stream")},
    )
    assert r_bomb.status_code == 400
    assert r_bomb.json()["detail"]["code"] == "security_violation"

    # 5. Tampered checksum rejected
    valid_bytes = _build_valid_slang_bytes(tmp_path)
    with zipfile.ZipFile(io.BytesIO(valid_bytes), "r") as zf:
        tampered_entries = {name: zf.read(name) for name in zf.namelist()}
    tampered_entries["oov_chains/proto.json"] = b'["sound a -> o"]'
    tampered_bytes = _make_zip_bytes(tampered_entries)
    r_chk = client.post(
        "/api/packs/upload",
        files={"file": ("tampered.slang", tampered_bytes, "application/octet-stream")},
    )
    assert r_chk.status_code == 400
    assert r_chk.json()["detail"]["code"] == "invalid_pack"

    # 6. Upload disabled returns 403
    cfg_ro = TranslatorWebConfig(packs_dir=packs_dir, cache_dir=tmp_path / "cache", allow_pack_upload=False)
    ro_client = TestClient(create_app(cfg_ro))
    r_dis = ro_client.post(
        "/api/packs/upload",
        files={"file": ("ok.slang", valid_bytes, "application/octet-stream")},
    )
    assert r_dis.status_code == 403


def test_ephemeral_pack_ram_only_session_isolation_ttl_and_lru(tmp_path: Path):
    now = [1000.0]
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    cache_dir = tmp_path / "cache"
    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=cache_dir,
        pack_idle_ttl_seconds=60,
        max_uploaded_packs=2,
    )
    store = PackStore(cfg, clock=lambda: now[0])
    app = create_app(cfg, pack_store=store)

    valid_bytes = _build_valid_slang_bytes(tmp_path, name="EphemeralTest")
    client_a = TestClient(app)
    client_b = TestClient(app)

    # Upload on Session A -> RAM only (packs_dir stays completely empty!)
    up_res = client_a.post(
        "/api/packs/upload",
        files={"file": ("demo.slang", valid_bytes, "application/octet-stream")},
    )
    assert up_res.status_code == 200, up_res.text
    pack_id = up_res.json()["pack_id"]
    assert up_res.json()["source"] == "ephemeral"
    assert list(packs_dir.iterdir()) == []

    # Session A sees its pack; Session B sees empty list and gets 404 on Session A's pack ID
    assert [p["pack_id"] for p in client_a.get("/api/packs").json()["packs"]] == [pack_id]
    assert client_b.get("/api/packs").json()["packs"] == []
    r_cross = client_b.post(
        "/api/translate",
        json={"pack_id": pack_id, "source_lang": "english", "target_lang": "proto", "text": "Water."},
    )
    assert r_cross.status_code == 404

    # Advance fake clock past TTL -> Session A receives explicit 410 pack_expired so UI can re-attach!
    now[0] += 65.0
    r_exp = client_a.post(
        "/api/translate",
        json={"pack_id": pack_id, "source_lang": "english", "target_lang": "proto", "text": "Water."},
    )
    assert r_exp.status_code == 410
    assert r_exp.json()["detail"]["code"] == "pack_expired"

    # LRU eviction when max_uploaded_packs=2 is exceeded
    p1 = client_a.post(
        "/api/packs/upload", files={"file": ("p1.slang", valid_bytes, "application/octet-stream")}
    ).json()["pack_id"]
    p2 = client_a.post(
        "/api/packs/upload", files={"file": ("p2.slang", valid_bytes, "application/octet-stream")}
    ).json()["pack_id"]
    p3 = client_a.post(
        "/api/packs/upload", files={"file": ("p3.slang", valid_bytes, "application/octet-stream")}
    ).json()["pack_id"]
    active_ids = {p["pack_id"] for p in client_a.get("/api/packs").json()["packs"]}
    assert active_ids == {p2, p3}
    r_lru = client_a.post(
        "/api/translate",
        json={"pack_id": p1, "source_lang": "english", "target_lang": "proto", "text": "Water."},
    )
    assert r_lru.status_code == 410
    assert r_lru.json()["detail"]["code"] == "pack_expired"
