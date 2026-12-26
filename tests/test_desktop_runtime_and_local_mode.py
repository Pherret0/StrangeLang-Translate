"""Tests for shared desktop runtime, parser overlay, Kaikki SQLite UI helpers, and local desktop mode."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from strangelang_translate.runtime.desktop_runtime import (
    DesktopSettings,
    KaikkiIndexManager,
    ParserInstallManager,
    UpdateCheckResult,
    activate_parser_overlay,
    check_github_release_update,
    get_app_data_dir,
    get_parser_overlay_dir,
    load_desktop_settings,
    refresh_thinc_torch_compat,
    save_desktop_settings,
    validate_kaikki_sqlite_db,
)
from strangelang_translate.translation.parsers.onnx_trf import _PROVIDER_PRIORITY
from strangelang_translate.web.app import create_app
from strangelang_translate.web.config import TranslateWebConfig

_FIXTURE_SLANG = Path(__file__).resolve().parent / "fixtures" / "kesh_family.slang"


def test_onnx_provider_priority_prefers_cuda_over_dml() -> None:
    providers = [ep for ep, _label in _PROVIDER_PRIORITY]
    assert providers.index("CUDAExecutionProvider") < providers.index("DmlExecutionProvider")
    assert providers.index("DmlExecutionProvider") < providers.index("CPUExecutionProvider")


def test_desktop_settings_and_overlay_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(data_dir))
    monkeypatch.setattr(sys, "path", list(sys.path))

    assert get_app_data_dir() == data_dir
    saved = DesktopSettings(
        preferred_parser_model="en_core_web_md",
        trf_backend="onnx_cuda",
        kaikki_offline_db=str(tmp_path / "kaikki_en.sqlite"),
        local_pack_paths=[str(_FIXTURE_SLANG)],
        check_for_updates=False,
    )
    save_desktop_settings(saved)
    loaded = load_desktop_settings()
    assert loaded == saved

    overlay_dir = get_parser_overlay_dir()
    dummy_pkg = overlay_dir / "dummy_overlay_mod_test"
    dummy_pkg.mkdir(parents=True, exist_ok=True)
    (dummy_pkg / "__init__.py").write_text("VALUE = 42\n", encoding="utf-8")

    activated = activate_parser_overlay()
    assert activated == overlay_dir.resolve()
    assert str(overlay_dir.resolve()) in sys.path


def test_parser_install_manager_cuda_and_cpu_packages(tmp_path: Path) -> None:
    recorded_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str], on_line) -> int:
        recorded_cmds.append(cmd)
        on_line("Downloading en_core_web_trf")
        on_line("Installing packages")
        return 0

    mgr = ParserInstallManager(
        data_dir=tmp_path,
        uv_resolver=lambda: Path("uv"),
        runner=_fake_runner,
    )

    cuda_pkgs = mgr.build_install_packages("en_core_web_trf", use_cuda=True)
    assert any("onnxruntime-gpu" in p for p in cuda_pkgs)
    assert "nvidia-cudnn-cu12" in cuda_pkgs
    assert any(p.startswith("torch") for p in cuda_pkgs)

    dml_pkgs = mgr.build_install_packages("en_core_web_trf", use_cuda=False)
    assert not any("onnxruntime-gpu" in p for p in dml_pkgs)

    job = mgr.start_install("en_core_web_trf", use_cuda=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        snap = mgr.get_job(job.job_id)
        if snap and snap.status in ("completed", "failed"):
            break
        time.sleep(0.02)

    snap = mgr.get_job(job.job_id)
    assert snap is not None
    assert snap.status == "completed"
    assert snap.use_cuda is True
    assert recorded_cmds and "--index-url" in recorded_cmds[0]


def test_kaikki_build_manager_and_sqlite_validation(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "mini_kaikki.jsonl"
    rows = [
        {"lang_code": "en", "word": "harbour", "pos": "noun", "sounds": [{"ipa": "/ˈhɑːbə/", "tags": ["RP"]}]},
        {"lang_code": "en", "word": "anchor", "pos": "verb", "sounds": [{"ipa": "/ˈæŋkə/"}]},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_db = tmp_path / "kaikki_en.sqlite"

    mgr = KaikkiIndexManager()
    job = mgr.start_build(jsonl_path, out_db)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        snap = mgr.get_job(job.job_id)
        if snap and snap.status in ("completed", "failed"):
            break
        time.sleep(0.02)

    snap = mgr.get_job(job.job_id)
    assert snap is not None
    assert snap.status == "completed"
    assert snap.entries_written >= 2

    info = validate_kaikki_sqlite_db(out_db)
    assert info["valid"] is True
    assert info["entry_count"] >= 2

    bad_db = tmp_path / "bad.sqlite"
    with sqlite3.connect(bad_db) as conn:
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
    with pytest.raises(ValueError):
        validate_kaikki_sqlite_db(bad_db)


def test_github_release_update_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRANGELANG_OFFLINE", "1")
    off = check_github_release_update("0.1.0", "Pherret0/StrangeLang-Translate")
    assert off.checked is False
    assert off.update_available is False

    monkeypatch.delenv("STRANGELANG_OFFLINE", raising=False)
    fake_payload = json.dumps(
        {
            "tag_name": "v0.2.5",
            "html_url": "https://github.com/Pherret0/StrangeLang-Translate/releases/tag/v0.2.5",
            "body": "Desktop release improvements.",
        }
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    with patch("urllib.request.urlopen", return_value=_FakeResp(fake_payload)):
        res: UpdateCheckResult = check_github_release_update("0.1.0", "Pherret0/StrangeLang-Translate")
    assert res.checked is True
    assert res.update_available is True
    assert res.latest_version == "0.2.5"


def test_web_hosted_mode_disables_local_desktop_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(tmp_path / "data"))
    app = create_app(
        TranslateWebConfig(
            packs_dir=tmp_path / "packs",
            static_dir=None,
            local_desktop_mode=False,
        )
    )
    client = TestClient(app)

    cfg = client.get("/api/config").json()
    assert cfg["local_desktop_mode"] is False

    assert client.post("/api/local/packs/open", json={"path": str(_FIXTURE_SLANG)}).status_code == 404
    assert client.get("/api/local/parser/options").status_code == 404
    assert client.get("/api/local/offline-dictionary").status_code == 404
    assert client.get("/api/update-check").status_code == 404


def test_local_desktop_mode_pack_persistence_dict_and_update_prefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(data_dir))
    monkeypatch.setenv("STRANGELANG_OFFLINE", "1")

    # Build a small valid SQLite index first
    jsonl_path = tmp_path / "mini.jsonl"
    jsonl_path.write_text(
        json.dumps({"lang_code": "en", "word": "harbour", "pos": "noun", "sounds": [{"ipa": "/ˈhɑːbə/"}]})
        + "\n",
        encoding="utf-8",
    )

    def _make_local_app():
        return create_app(
            TranslateWebConfig(
                packs_dir=tmp_path / "packs",
                static_dir=None,
                local_desktop_mode=True,
                session_token="test-desktop-token",
            )
        )

    app = _make_local_app()
    client = TestClient(app)

    # Unauthorized without token when session_token is configured
    assert client.get("/api/config").status_code == 401
    # Token cookie handoff on '/'
    boot = client.get("/?token=test-desktop-token", follow_redirects=False)
    assert boot.status_code == 302

    cfg = client.get("/api/config").json()
    assert cfg["local_desktop_mode"] is True

    # Open local .slang pack
    opened = client.post("/api/local/packs/open", json={"path": str(_FIXTURE_SLANG)})
    assert opened.status_code == 200
    pack_id = opened.json()["pack_id"]
    assert opened.json()["source"] == "local"

    # Restart app: local pack stays mounted
    client2 = TestClient(_make_local_app())
    client2.get("/?token=test-desktop-token", follow_redirects=False)
    packs2 = client2.get("/api/packs").json()["packs"]
    assert any(p["pack_id"] == pack_id for p in packs2)

    # Build & auto-mount offline dictionary via local endpoint
    build_resp = client2.post(
        "/api/local/offline-dictionary/build",
        json={"input_path": str(jsonl_path)},
    )
    assert build_resp.status_code == 200
    job_id = build_resp.json()["job_id"]
    for _ in range(100):
        st = client2.get(f"/api/local/offline-dictionary/build/{job_id}").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.02)
    assert st["status"] == "completed"

    dict_status = client2.get("/api/local/offline-dictionary").json()
    assert dict_status["mounted"] is True
    assert dict_status["entry_count"] >= 1

    unmount = client2.post("/api/local/offline-dictionary/unmount").json()
    assert unmount["mounted"] is False

    mount_again = client2.post(
        "/api/local/offline-dictionary/mount",
        json={"path": dict_status["path"]},
    )
    assert mount_again.status_code == 200
    assert mount_again.json()["mounted"] is True

    # Parser options & update preference opt-out
    opts = client2.get("/api/local/parser/options").json()
    assert [m["id"] for m in opts["models"]] == [
        "en_core_web_trf",
        "en_core_web_lg",
        "en_core_web_md",
        "en_core_web_sm",
    ]

    pref = client2.post("/api/local/update-preferences", json={"check_for_updates": False})
    assert pref.status_code == 200
    assert pref.json()["check_for_updates"] is False
    upd = client2.get("/api/update-check").json()
    assert upd["checked"] is False
    assert upd["check_for_updates"] is False

    # Close/unpin local pack
    deleted = client2.delete(f"/api/local/packs/{pack_id}")
    assert deleted.status_code == 200
    assert load_desktop_settings().local_pack_paths == []


def test_activate_parser_overlay_refreshes_catalogue_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    data_dir = tmp_path / "data"
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(data_dir))
    monkeypatch.setattr(sys, "path", list(sys.path))

    overlay_dir = get_parser_overlay_dir()
    overlay_dir.mkdir(parents=True, exist_ok=True)

    sentinel = object()
    fake_catalogue = types.ModuleType("catalogue")
    fake_catalogue.AVAILABLE_ENTRY_POINTS = sentinel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "catalogue", fake_catalogue)

    fresh_eps = ("fresh_ep",)
    with patch("importlib.metadata.entry_points", return_value=fresh_eps):
        activate_parser_overlay()

    assert fake_catalogue.AVAILABLE_ENTRY_POINTS == fresh_eps


def test_refresh_thinc_torch_compat_updates_stale_thinc_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.6.0+cpu"  # type: ignore[attr-defined]
    fake_cuda = types.SimpleNamespace(
        device_count=lambda: 0,
        amp=types.SimpleNamespace(
            common=types.SimpleNamespace(amp_definitely_not_available=lambda: True)
        ),
    )
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_built=lambda: False, is_available=lambda: False)
    )
    fake_dlpack = types.ModuleType("torch.utils.dlpack")
    fake_utils = types.ModuleType("torch.utils")
    fake_utils.dlpack = fake_dlpack  # type: ignore[attr-defined]
    fake_torch.utils = fake_utils  # type: ignore[attr-defined]

    stale_compat = types.ModuleType("thinc.compat")
    stale_compat.torch = None  # type: ignore[attr-defined]
    stale_compat.has_torch = False  # type: ignore[attr-defined]
    stale_compat.has_torch_cuda_gpu = False  # type: ignore[attr-defined]
    stale_compat.has_torch_mps = False  # type: ignore[attr-defined]
    stale_compat.has_torch_mps_gpu = False  # type: ignore[attr-defined]
    stale_compat.has_torch_gpu = False  # type: ignore[attr-defined]
    stale_compat.has_torch_amp = False  # type: ignore[attr-defined]
    stale_compat.has_cupy_gpu = False  # type: ignore[attr-defined]
    stale_compat.has_gpu = False  # type: ignore[attr-defined]

    stale_scaler = types.ModuleType("thinc.shims.pytorch_grad_scaler")
    stale_scaler.torch = None  # type: ignore[attr-defined]
    stale_scaler.has_torch_amp = False  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "torch.utils.dlpack", fake_dlpack)
    monkeypatch.setitem(sys.modules, "thinc.compat", stale_compat)
    monkeypatch.setitem(sys.modules, "thinc.shims.pytorch_grad_scaler", stale_scaler)

    assert refresh_thinc_torch_compat() is True
    assert stale_compat.torch is fake_torch
    assert stale_compat.has_torch is True
    assert stale_scaler.torch is fake_torch
    assert stale_scaler.has_torch_amp is False


def test_local_desktop_defaults_to_trf_when_installed_and_hosted_stays_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(data_dir))
    monkeypatch.delenv("STRANGELANG_SPACY_MODEL", raising=False)

    with (
        patch("spacy.util.is_package", side_effect=lambda name: name in {"en_core_web_trf", "en_core_web_md"}),
        patch(
            "strangelang_translate.web.app.spacy_model_is_installed",
            side_effect=lambda name: name in {"en_core_web_trf", "en_core_web_md"},
        ),
    ):
        local_app = create_app(
            TranslateWebConfig(
                packs_dir=tmp_path / "packs",
                static_dir=None,
                local_desktop_mode=True,
            )
        )
        hosted_app = create_app(
            TranslateWebConfig(
                packs_dir=tmp_path / "packs",
                static_dir=None,
                local_desktop_mode=False,
            )
        )

    assert local_app.state.config.spacy_model == "en_core_web_trf"
    assert hosted_app.state.config.spacy_model == "en_core_web_md"


def test_local_parser_select_returns_400_on_load_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("STRANGELANG_DATA_DIR", str(data_dir))

    app = create_app(
        TranslateWebConfig(
            packs_dir=tmp_path / "packs",
            static_dir=None,
            local_desktop_mode=True,
        )
    )
    app.state.config.spacy_model = "en_core_web_md"
    client = TestClient(app)

    with (
        patch(
            "strangelang_translate.web.app.spacy_model_is_installed",
            return_value=True,
        ),
        patch(
            "strangelang_translate.web.app.SpacyParserAdapter",
            side_effect=ValueError("[E002] Can't find factory for 'curated_transformer'"),
        ),
    ):
        resp = client.post(
            "/api/local/parser/select",
            json={"model_id": "en_core_web_trf", "backend": "auto"},
        )

    assert resp.status_code == 400
    body = resp.json()
    assert body["detail"]["code"] == "parser_load_failed"
    assert "curated_transformer" in body["detail"]["message"]
    assert app.state.config.spacy_model == "en_core_web_md"


def test_translate_parser_prewarm_runs_async_without_blocking_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    assert TranslateWebConfig().prewarm_parser is False

    started = threading.Event()
    release = threading.Event()
    called_with: list[tuple[str, str]] = []

    def _fake_load(model_name: str, trf_backend: str = "auto"):
        called_with.append((model_name, trf_backend))
        started.set()
        release.wait(timeout=3.0)
        return (None, "onnx_dml", threading.RLock())

    monkeypatch.setattr(
        "strangelang_translate.translation.parsers.spacy_adapter._load_spacy_cached",
        _fake_load,
    )

    app = create_app(
        TranslateWebConfig(
            packs_dir=tmp_path / "packs",
            static_dir=None,
            spacy_model="en_core_web_trf",
            trf_backend="auto",
            prewarm_parser=True,
        )
    )
    with TestClient(app) as client:
        assert started.wait(timeout=2.0)
        # /api/health returns immediately even while parser pre-warm thread is still blocked
        health = client.get("/api/health")
        assert health.status_code == 200
        release.set()

    assert called_with == [("en_core_web_trf", "auto")]


def test_desktop_settings_ipa_chart_layout_default_and_roundtrip(tmp_path: Path) -> None:
    from strangelang_translate.runtime.desktop_runtime import (
        DesktopSettings,
        load_desktop_settings,
        save_desktop_settings,
    )

    data_dir = tmp_path / "data"
    assert load_desktop_settings(data_dir).ipa_chart_layout == "official"
    save_desktop_settings(DesktopSettings(ipa_chart_layout="wikipedia"), data_dir)
    assert load_desktop_settings(data_dir).ipa_chart_layout == "wikipedia"
