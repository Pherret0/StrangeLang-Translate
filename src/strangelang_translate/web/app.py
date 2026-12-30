"""FastAPI web application for the standalone BSD-3-Clause StrangeLang Translate."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from strangelang_translate import __version__
from strangelang_translate.models.lexicon import LexicalRegister
from strangelang_translate.pack.loader import SecurityError
from strangelang_translate.runtime.desktop_runtime import (
    KaikkiIndexManager,
    ParserInstallManager,
    activate_parser_overlay,
    check_github_release_update,
    detect_nvidia_gpu,
    get_app_data_dir,
    get_parser_overlay_dir,
    load_desktop_settings,
    save_desktop_settings,
    seed_bundled_dict_cache,
    validate_kaikki_sqlite_db,
)
from strangelang_translate.translation.parsers import (
    SpacyParserAdapter,
    list_spacy_parser_options,
    peek_spacy_backend,
    resolve_default_spacy_model,
    spacy_model_is_installed,
)
from strangelang_translate.web.config import TranslateWebConfig
from strangelang_translate.web.pack_store import (
    LoadedPackEntry,
    PackExpiredError,
    PackNotFoundError,
    PackStore,
    available_registers_for_state,
)
from strangelang_translate.web.rate_limit import KaikkiRateLimiter
from strangelang_translate.web.schemas import (
    HealthResponse,
    InstallParserRequest,
    LanguageSummary,
    OfflineDictBuildRequest,
    OfflineDictMountRequest,
    OpenLocalPackRequest,
    PacksListResponse,
    PackSummary,
    SelectParserRequest,
    TranslateRequest,
    TranslateResponse,
    TranslateCapabilitiesResponse,
    UpdatePreferenceRequest,
)

_SESSION_COOKIE = "sl_session"
_DESKTOP_TOKEN_COOKIE = "sl_desktop_token"
_VALID_REGISTERS: set[str] = {"colloquial", "neutral", "formal", "conservative", "archaic"}


def _pack_to_summary(entry: LoadedPackEntry) -> PackSummary:
    langs: list[LanguageSummary] = []
    for nid, st in entry.bundle.languages.items():
        langs.append(
            LanguageSummary(
                node_id=nid,
                name=st.metadata.name,
                registers=available_registers_for_state(entry, nid),
            )
        )
    return PackSummary(
        pack_id=entry.pack_id,
        source=entry.source,  # type: ignore[arg-type]
        filename=entry.filename,
        source_path=entry.source_path,
        family_name=entry.bundle.manifest.family_name,
        root_node_id=entry.bundle.manifest.root_node_id,
        languages=langs,
        dataset_licence_policy=entry.bundle.manifest.dataset_licence_policy,
        licence_notice=entry.bundle.manifest.licence_notice,
        datasets_used=list(entry.bundle.manifest.datasets_used),
    )


def _client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for", "").strip()
        if xff:
            return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _resolve_session(request: Request) -> tuple[str, bool]:
    existing = (request.cookies.get(_SESSION_COOKIE) or "").strip()
    if existing and len(existing) >= 12 and all(ch.isalnum() or ch in "-_" for ch in existing):
        return existing, False
    return secrets.token_urlsafe(18), True


def _attach_session_cookie(response: Response, session_id: str, request: Request) -> None:
    response.set_cookie(
        key=_SESSION_COOKIE,
        value=session_id,
        httponly=True,
        samesite="lax",
        secure=(request.url.scheme == "https"),
        path="/",
    )


def create_app(
    config: TranslateWebConfig | None = None,
    *,
    pack_store: PackStore | None = None,
    rate_limiter: KaikkiRateLimiter | None = None,
) -> FastAPI:
    """Create and configure the standalone StrangeLang Translate FastAPI app."""
    cfg = config or TranslateWebConfig.from_env()
    if cfg.local_desktop_mode:
        activate_parser_overlay()
        seeded_cache = seed_bundled_dict_cache()
        if cfg.cache_dir is None and seeded_cache is not None:
            cfg.cache_dir = seeded_cache
        desktop_settings = load_desktop_settings()
        if not cfg.spacy_model_explicit:
            if (
                desktop_settings.preferred_parser_model
                and spacy_model_is_installed(desktop_settings.preferred_parser_model)
            ):
                cfg.spacy_model = desktop_settings.preferred_parser_model
            else:
                cfg.spacy_model = resolve_default_spacy_model(
                    None,
                    fallback_order=(
                        "en_core_web_trf",
                        "en_core_web_md",
                        "en_core_web_lg",
                        "en_core_web_sm",
                    ),
                )
        if desktop_settings.trf_backend:
            cfg.trf_backend = desktop_settings.trf_backend
        if cfg.kaikki_offline_db is None and desktop_settings.kaikki_offline_db:
            cand_db = Path(desktop_settings.kaikki_offline_db)
            if cand_db.is_file():
                cfg.kaikki_offline_db = cand_db
        combined_paths: list[Path] = []
        seen_paths: set[str] = set()
        for raw_p in [*desktop_settings.local_pack_paths, *cfg.initial_pack_paths]:
            p = Path(raw_p)
            key = str(p.expanduser().resolve()) if p.exists() else str(p)
            if key not in seen_paths:
                seen_paths.add(key)
                combined_paths.append(p)
        cfg.initial_pack_paths = combined_paths
    else:
        desktop_settings = None

    store = pack_store or PackStore(cfg)
    limiter = rate_limiter or KaikkiRateLimiter(
        session_limit=cfg.kaikki_session_rate_limit,
        ip_limit=cfg.kaikki_ip_rate_limit,
        global_rps=cfg.kaikki_global_rps,
    )
    trans_semaphore = asyncio.Semaphore(cfg.max_concurrent_translations)
    parser_installer = ParserInstallManager()
    kaikki_builder = KaikkiIndexManager()
    nvidia_gpu = detect_nvidia_gpu() if cfg.local_desktop_mode else {"detected": False}

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        if cfg.prewarm_parser:
            def _warm_parser() -> None:
                try:
                    from strangelang_translate.translation.parsers.spacy_adapter import (
                        _load_spacy_cached,
                    )

                    _nlp, _backend, _lock = _load_spacy_cached(cfg.spacy_model, cfg.trf_backend)
                    if _nlp is not None:
                        with _lock:
                            _nlp("The dog runs.")
                except Exception as exc:
                    logging.getLogger("strangelang_translate.web").info(
                        "Background parser pre-warm skipped for '%s': %s",
                        cfg.spacy_model,
                        exc,
                    )

            threading.Thread(
                target=_warm_parser,
                name="sl_translate_parser_prewarm",
                daemon=True,
            ).start()
        yield

    app = FastAPI(
        title="StrangeLang Translate",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    app.state.config = cfg
    app.state.pack_store = store
    app.state.rate_limiter = limiter
    app.state.parser_install_manager = parser_installer
    app.state.kaikki_index_manager = kaikki_builder

    @app.middleware("http")
    async def _session_and_security_middleware(request: Request, call_next: Any) -> Response:
        req_path = request.url.path
        if cfg.session_token:
            if req_path == "/" and "token" in request.query_params:
                tok = request.query_params.get("token", "")
                if not hmac.compare_digest(tok, cfg.session_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": {"code": "unauthorized", "message": "Invalid launch token."}},
                    )
                remaining = {k: v for k, v in request.query_params.items() if k != "token"}
                target = "/" + (f"?{urlencode(remaining)}" if remaining else "")
                resp = RedirectResponse(url=target, status_code=302)
                resp.headers["Cache-Control"] = "no-store"
                resp.set_cookie(
                    key=_DESKTOP_TOKEN_COOKIE,
                    value=cfg.session_token,
                    httponly=True,
                    samesite="strict",
                    path="/",
                )
                return resp
            if req_path.startswith("/api/") and req_path != "/api/health":
                cookie_tok = request.cookies.get(_DESKTOP_TOKEN_COOKIE, "")
                hdr_tok = request.headers.get("x-translate-token", "")
                authed = (
                    (cookie_tok and hmac.compare_digest(cookie_tok, cfg.session_token))
                    or (hdr_tok and hmac.compare_digest(hdr_tok, cfg.session_token))
                )
                if not authed:
                    return JSONResponse(
                        status_code=401,
                        content={"detail": {"code": "unauthorized", "message": "Desktop authentication required."}},
                    )

        sid, is_new = _resolve_session(request)
        request.state.session_id = sid
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if is_new:
            _attach_session_cookie(response, sid, request)
        return response

    def _get_sid(request: Request) -> str:
        return str(getattr(request.state, "session_id", ""))

    @app.get("/api/health", response_model=HealthResponse)
    async def api_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            server_packs_loaded=store.server_pack_count(),
        )

    def _require_local_desktop() -> None:
        if not cfg.local_desktop_mode:
            raise HTTPException(status_code=404, detail="Not found")

    def _kaikki_status_dict() -> dict[str, Any]:
        db_path = cfg.kaikki_offline_db
        if db_path is None or not db_path.is_file():
            return {
                "mounted": False,
                "path": None,
                "entry_count": None,
                "size_bytes": None,
            }
        try:
            info = validate_kaikki_sqlite_db(db_path)
            return {
                "mounted": True,
                "path": info["path"],
                "entry_count": info["entry_count"],
                "size_bytes": info["size_bytes"],
            }
        except (OSError, ValueError):
            return {
                "mounted": True,
                "path": str(db_path),
                "entry_count": None,
                "size_bytes": db_path.stat().st_size if db_path.exists() else None,
            }

    @app.get("/api/config", response_model=TranslateCapabilitiesResponse)
    async def api_config() -> TranslateCapabilitiesResponse:
        k_info = _kaikki_status_dict() if cfg.local_desktop_mode else {
            "mounted": bool(cfg.kaikki_offline_db is not None and cfg.kaikki_offline_db.exists()),
            "path": None,
            "entry_count": None,
        }
        cur_settings = load_desktop_settings() if cfg.local_desktop_mode else None
        return TranslateCapabilitiesResponse(
            allow_pack_upload=cfg.allow_pack_upload,
            max_text_chars=cfg.max_text_chars,
            max_file_upload_mb=cfg.max_file_upload_mb,
            max_pack_upload_mb=cfg.max_pack_upload_mb,
            pack_idle_ttl_seconds=cfg.pack_idle_ttl_seconds,
            kaikki_offline_mounted=bool(k_info["mounted"]),
            live_kaikki_enabled=cfg.enable_live_kaikki,
            parser_model=cfg.spacy_model,
            parser_backend=peek_spacy_backend(cfg.spacy_model, cfg.trf_backend),
            local_desktop_mode=cfg.local_desktop_mode,
            nvidia_gpu_detected=bool(nvidia_gpu.get("detected", False)) if cfg.local_desktop_mode else False,
            kaikki_offline_path=k_info["path"],
            kaikki_entry_count=k_info["entry_count"],
            check_for_updates=cur_settings.check_for_updates if cur_settings is not None else False,
            ipa_ui_font=cur_settings.ipa_ui_font if cur_settings is not None else "andika",
            ipa_readout_font=cur_settings.ipa_readout_font if cur_settings is not None else "gentium",
            show_advanced_typology=cur_settings.show_advanced_typology if cur_settings is not None else False,
            enable_extipa=cur_settings.enable_extipa if cur_settings is not None else False,
            enable_para_ipa=cur_settings.enable_para_ipa if cur_settings is not None else False,
            show_rare_typology=cur_settings.show_rare_typology if cur_settings is not None else False,
            enable_xsampa_input=cur_settings.enable_xsampa_input if cur_settings is not None else False,
        )

    @app.get("/api/metrics")
    async def api_metrics(request: Request) -> JSONResponse:
        expected = cfg.admin_metrics_token
        if not expected:
            raise HTTPException(status_code=404, detail="Not found")
        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        provided = auth_header[len("Bearer ") :].strip()
        if not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Invalid metrics token")
        rl_snap = limiter.snapshot()
        mounted_db = bool(cfg.kaikki_offline_db is not None and cfg.kaikki_offline_db.exists())
        stale_hits = int(rl_snap.get("offline_stale_hits", 0))
        return JSONResponse(
            {
                "rate_limiter": rl_snap,
                "kaikki_offline": {
                    "mounted": mounted_db,
                    "path": str(cfg.kaikki_offline_db) if cfg.kaikki_offline_db else None,
                    "stale_hits": stale_hits,
                    "sample_words": rl_snap.get("offline_stale_sample_words", []),
                    "update_recommended": bool(rl_snap.get("offline_update_recommended", False)),
                    "hint": (
                        "Some words missed the mounted offline Kaikki SQLite index and resolved on live kaikki.org; "
                        "rebuild kaikki_en.sqlite with build-kaikki-index to refresh your offline snapshot."
                        if stale_hits > 0
                        else None
                    ),
                },
                "pack_store": store.metrics_snapshot(),
                "config": {
                    "pack_idle_ttl_seconds": cfg.pack_idle_ttl_seconds,
                    "max_uploaded_packs": cfg.max_uploaded_packs,
                    "kaikki_session_rate_limit": cfg.kaikki_session_rate_limit,
                    "kaikki_ip_rate_limit": cfg.kaikki_ip_rate_limit,
                    "kaikki_global_rps": cfg.kaikki_global_rps,
                    "parser_model": cfg.spacy_model,
                    "parser_backend": peek_spacy_backend(cfg.spacy_model, cfg.trf_backend),
                },
            }
        )

    @app.get("/api/packs", response_model=PacksListResponse)
    async def api_list_packs(sid: str = Depends(_get_sid)) -> PacksListResponse:
        entries = store.list_for_session(sid)
        return PacksListResponse(packs=[_pack_to_summary(e) for e in entries])

    @app.post("/api/packs/upload", response_model=PackSummary)
    async def api_upload_pack(
        request: Request,
        file: UploadFile = File(...),
        sid: str = Depends(_get_sid),
    ) -> PackSummary:
        if not cfg.allow_pack_upload:
            raise HTTPException(
                status_code=403,
                detail={"code": "upload_disabled", "message": "Visitor .slang uploads are disabled on this server."},
            )
        fname = (file.filename or "uploaded.slang").strip()
        if not fname.lower().endswith(".slang"):
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_extension", "message": "Only .slang pack files may be uploaded."},
            )

        max_bytes = cfg.max_pack_upload_mb * 1024 * 1024
        raw = await file.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "pack_too_large",
                    "message": f"Uploaded .slang pack exceeds {cfg.max_pack_upload_mb} MB limit.",
                },
            )
        try:
            entry = store.add_ephemeral_pack(sid, fname, raw)
        except SecurityError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "security_violation", "message": str(exc)},
            ) from exc
        except (zipfile.BadZipFile, ValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_pack", "message": f"Invalid .slang bundle: {exc}"},
            ) from exc
        return _pack_to_summary(entry)

    @app.delete("/api/packs/{pack_id}")
    async def api_delete_pack(pack_id: str, sid: str = Depends(_get_sid)) -> JSONResponse:
        removed = store.delete_ephemeral_pack(sid, pack_id)
        if not removed and cfg.local_desktop_mode:
            removed_path = store.remove_local_pack(pack_id)
            if removed_path is not None:
                settings = load_desktop_settings()
                settings.local_pack_paths = [
                    p for p in settings.local_pack_paths if p != removed_path
                ]
                save_desktop_settings(settings)
                removed = True
        if not removed:
            raise HTTPException(
                status_code=404,
                detail={"code": "pack_not_found", "message": f"Ephemeral pack '{pack_id}' not found."},
            )
        return JSONResponse({"deleted": pack_id})

    @app.post("/api/local/packs/open", response_model=PackSummary)
    async def api_local_open_pack(req: OpenLocalPackRequest) -> PackSummary:
        _require_local_desktop()
        target = Path(req.path).expanduser()
        if target.suffix.lower() != ".slang":
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_extension", "message": "Only .slang pack files may be opened."},
            )
        if not target.is_file():
            raise HTTPException(
                status_code=404,
                detail={"code": "file_not_found", "message": f"Pack file not found: {target}"},
            )
        try:
            entry = store.add_local_pack(target)
        except SecurityError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "security_violation", "message": str(exc)},
            ) from exc
        except (zipfile.BadZipFile, ValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_pack", "message": f"Invalid .slang bundle: {exc}"},
            ) from exc
        settings = load_desktop_settings()
        if entry.source_path and entry.source_path not in settings.local_pack_paths:
            settings.local_pack_paths.append(entry.source_path)
            save_desktop_settings(settings)
        return _pack_to_summary(entry)

    @app.delete("/api/local/packs/{pack_id}")
    async def api_local_delete_pack(pack_id: str) -> JSONResponse:
        _require_local_desktop()
        removed_path = store.remove_local_pack(pack_id)
        if removed_path is None:
            raise HTTPException(
                status_code=404,
                detail={"code": "pack_not_found", "message": f"Local pack '{pack_id}' not found."},
            )
        settings = load_desktop_settings()
        settings.local_pack_paths = [p for p in settings.local_pack_paths if p != removed_path]
        save_desktop_settings(settings)
        return JSONResponse({"deleted": pack_id})

    @app.get("/api/local/parser/options")
    async def api_local_parser_options() -> JSONResponse:
        _require_local_desktop()
        return JSONResponse(
            {
                "models": list_spacy_parser_options(),
                "current_model": cfg.spacy_model,
                "current_backend": peek_spacy_backend(cfg.spacy_model, cfg.trf_backend),
                "nvidia_gpu": nvidia_gpu,
                "overlay_dir": str(get_parser_overlay_dir()),
            }
        )

    @app.post("/api/local/parser/select")
    async def api_local_parser_select(req: SelectParserRequest) -> JSONResponse:
        _require_local_desktop()
        model_id = req.model_id.strip()
        if model_id not in {m["id"] for m in list_spacy_parser_options()}:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_parser_model", "message": f"Unsupported parser model '{model_id}'."},
            )
        if not spacy_model_is_installed(model_id):
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "parser_not_installed",
                    "message": f"Parser model '{model_id}' is not installed yet.",
                },
            )
        eff_backend = req.backend.strip() or "auto"
        try:
            adapter = SpacyParserAdapter(model_name=model_id, trf_backend=eff_backend)
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "parser_load_failed", "message": str(exc)},
            ) from exc
        cfg.spacy_model = model_id
        cfg.trf_backend = eff_backend
        store.rebuild_services()
        settings = load_desktop_settings()
        settings.preferred_parser_model = cfg.spacy_model
        settings.trf_backend = cfg.trf_backend
        save_desktop_settings(settings)
        return JSONResponse(
            {
                "current_model": cfg.spacy_model,
                "current_backend": adapter.active_backend,
            }
        )

    @app.post("/api/local/parser/install")
    async def api_local_parser_install(req: InstallParserRequest) -> JSONResponse:
        _require_local_desktop()
        try:
            job = app.state.parser_install_manager.start_install(
                req.model_id.strip(),
                use_cuda=req.use_cuda,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "invalid_parser_model", "message": str(exc)}) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail={"code": "install_in_progress", "message": str(exc)}) from exc
        return JSONResponse(job.model_dump())

    @app.get("/api/local/parser/install/{job_id}")
    async def api_local_parser_install_status(job_id: str) -> JSONResponse:
        _require_local_desktop()
        job = app.state.parser_install_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"code": "job_not_found", "message": "Install job not found."})
        return JSONResponse(job.model_dump())

    @app.get("/api/local/offline-dictionary")
    async def api_local_offline_dictionary() -> JSONResponse:
        _require_local_desktop()
        return JSONResponse(_kaikki_status_dict())

    @app.post("/api/local/offline-dictionary/mount")
    async def api_local_offline_dictionary_mount(req: OfflineDictMountRequest) -> JSONResponse:
        _require_local_desktop()
        try:
            info = validate_kaikki_sqlite_db(Path(req.path))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"code": "file_not_found", "message": str(exc)}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"code": "invalid_dictionary", "message": str(exc)}) from exc
        cfg.kaikki_offline_db = Path(info["path"])
        store.rebuild_services()
        settings = load_desktop_settings()
        settings.kaikki_offline_db = info["path"]
        save_desktop_settings(settings)
        return JSONResponse({"mounted": True, **info})

    @app.post("/api/local/offline-dictionary/unmount")
    async def api_local_offline_dictionary_unmount() -> JSONResponse:
        _require_local_desktop()
        cfg.kaikki_offline_db = None
        store.rebuild_services()
        settings = load_desktop_settings()
        settings.kaikki_offline_db = None
        save_desktop_settings(settings)
        return JSONResponse(_kaikki_status_dict())

    @app.post("/api/local/offline-dictionary/build")
    async def api_local_offline_dictionary_build(req: OfflineDictBuildRequest) -> JSONResponse:
        _require_local_desktop()
        out_path = (
            Path(req.output_path).expanduser()
            if req.output_path and req.output_path.strip()
            else (get_app_data_dir() / "kaikki_en.sqlite")
        )

        def _on_done(done_job: Any) -> None:
            built = Path(done_job.output_path)
            if built.is_file():
                cfg.kaikki_offline_db = built
                store.rebuild_services()
                s = load_desktop_settings()
                s.kaikki_offline_db = str(built)
                save_desktop_settings(s)

        try:
            job = app.state.kaikki_index_manager.start_build(
                Path(req.input_path),
                out_path,
                on_complete=_on_done,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail={"code": "file_not_found", "message": str(exc)}) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail={"code": "build_in_progress", "message": str(exc)}) from exc
        return JSONResponse(job.model_dump())

    @app.get("/api/local/offline-dictionary/build/{job_id}")
    async def api_local_offline_dictionary_build_status(job_id: str) -> JSONResponse:
        _require_local_desktop()
        job = app.state.kaikki_index_manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail={"code": "job_not_found", "message": "Build job not found."})
        return JSONResponse(job.model_dump())

    @app.get("/api/update-check")
    async def api_update_check() -> JSONResponse:
        _require_local_desktop()
        settings = load_desktop_settings()
        if not settings.check_for_updates:
            return JSONResponse(
                {
                    "checked": False,
                    "update_available": False,
                    "current_version": __version__,
                    "check_for_updates": False,
                    "dismissed_update_version": settings.dismissed_update_version,
                }
            )
        res = await asyncio.to_thread(
            check_github_release_update,
            __version__,
            cfg.update_repo,
        )
        data = res.model_dump()
        data["check_for_updates"] = settings.check_for_updates
        data["dismissed_update_version"] = settings.dismissed_update_version
        return JSONResponse(data)

    @app.post("/api/local/update-preferences")
    async def api_local_update_preferences(req: UpdatePreferenceRequest) -> JSONResponse:
        _require_local_desktop()
        settings = load_desktop_settings()
        if req.check_for_updates is not None:
            settings.check_for_updates = req.check_for_updates
        if req.dismissed_update_version is not None:
            settings.dismissed_update_version = req.dismissed_update_version or None
        if req.ipa_ui_font is not None:
            settings.ipa_ui_font = req.ipa_ui_font
        if req.ipa_readout_font is not None:
            settings.ipa_readout_font = req.ipa_readout_font
        if req.show_advanced_typology is not None:
            settings.show_advanced_typology = req.show_advanced_typology
        if req.enable_extipa is not None:
            settings.enable_extipa = req.enable_extipa
        if req.enable_para_ipa is not None:
            settings.enable_para_ipa = req.enable_para_ipa
        if req.show_rare_typology is not None:
            settings.show_rare_typology = req.show_rare_typology
        if req.enable_xsampa_input is not None:
            settings.enable_xsampa_input = req.enable_xsampa_input
        save_desktop_settings(settings)
        return JSONResponse(
            {
                "check_for_updates": settings.check_for_updates,
                "dismissed_update_version": settings.dismissed_update_version,
                "ipa_ui_font": settings.ipa_ui_font,
                "ipa_readout_font": settings.ipa_readout_font,
                "show_advanced_typology": settings.show_advanced_typology,
                "enable_extipa": settings.enable_extipa,
                "enable_para_ipa": settings.enable_para_ipa,
                "show_rare_typology": settings.show_rare_typology,
                "enable_xsampa_input": settings.enable_xsampa_input,
            }
        )

    async def _run_translation(
        *,
        entry: LoadedPackEntry,
        sid: str,
        client_ip: str,
        text: str,
        source_lang: str,
        target_lang: str,
        register: LexicalRegister | None,
        disambiguation_mode: Literal["auto_review", "interactive"],
        manual_tags: dict[str, str],
        include_ipa: bool,
        filename: str | None = None,
    ) -> TranslateResponse:
        svc = entry.service
        avail_langs = {"english"} | set(svc.languages.keys())
        src_clean = source_lang.strip()
        dst_clean = target_lang.strip()
        src_lookup = "english" if src_clean.lower() == "english" else src_clean
        dst_lookup = "english" if dst_clean.lower() == "english" else dst_clean
        if src_lookup not in avail_langs:
            raise HTTPException(
                status_code=400,
                detail={"code": "unknown_language", "message": f"Unknown source language '{source_lang}'."},
            )
        if dst_lookup not in avail_langs:
            raise HTTPException(
                status_code=400,
                detail={"code": "unknown_language", "message": f"Unknown target language '{target_lang}'."},
            )
        if src_lookup == dst_lookup:
            raise HTTPException(
                status_code=400,
                detail={"code": "identical_languages", "message": "Source and target languages must differ."},
            )

        svc_mode: Literal["auto", "prompt_payload"] = (
            "prompt_payload" if disambiguation_mode == "interactive" else "auto"
        )

        def _rate_hook(word: str) -> tuple[bool, str | None]:
            return limiter.check_and_consume(sid, client_ip, entry.pack_id, word)

        offline_db_name = cfg.kaikki_offline_db.name if cfg.kaikki_offline_db else ""

        def _stale_hook(word: str, lookup: str) -> None:
            limiter.record_offline_stale_hit(entry.pack_id, word, lookup, offline_db=offline_db_name)

        def _sync_exec() -> TranslateResponse:
            if "\n\n" in text or len(text) > 500 or filename is not None:
                doc = svc.translate_document(
                    text=text,
                    source_lang=src_clean,
                    target_lang=dst_clean,
                    disambiguation_mode=svc_mode,
                    manual_tags=manual_tags,
                    register=register,
                    kaikki_rate_limiter=_rate_hook,
                    allow_live_kaikki=cfg.enable_live_kaikki,
                    on_offline_stale_hit=_stale_hook,
                )
                st_val: Literal["complete", "needs_disambiguation"] = (
                    "needs_disambiguation"
                    if (doc.unresolved_prompts and svc_mode == "prompt_payload")
                    else "complete"
                )
                return TranslateResponse(
                    status=st_val,
                    text=doc.text,
                    ipa=doc.ipa if include_ipa else None,
                    unresolved_prompts=doc.unresolved_prompts,
                    applied_tags=doc.applied_tags,
                    oov_borrowings=doc.oov_borrowings,
                    warnings=doc.warnings,
                    rate_limit_notice=doc.rate_limit_notice,
                    rate_limited_words=doc.rate_limited_words,
                    sentence_count=doc.sentence_count,
                    paragraph_count=doc.paragraph_count,
                    filename=filename,
                )

            res = svc.translate(
                text=text,
                source_lang=src_clean,
                target_lang=dst_clean,
                disambiguation_mode=svc_mode,
                manual_tags=manual_tags,
                register=register,
                kaikki_rate_limiter=_rate_hook,
                allow_live_kaikki=cfg.enable_live_kaikki,
                on_offline_stale_hit=_stale_hook,
            )
            return TranslateResponse(
                status=res.status,
                text=res.text,
                ipa=res.ipa if include_ipa else None,
                unresolved_prompts=res.unresolved_prompts,
                applied_tags=res.applied_tags,
                oov_borrowings=res.oov_borrowings,
                warnings=res.warnings,
                rate_limit_notice=res.rate_limit_notice,
                rate_limited_words=res.rate_limited_words,
                sentence_count=1 if res.text else 0,
                paragraph_count=1 if res.text else 0,
                filename=filename,
            )

        async with trans_semaphore:
            return await asyncio.to_thread(_sync_exec)

    @app.post("/api/translate", response_model=TranslateResponse)
    async def api_translate(
        req: TranslateRequest,
        request: Request,
        sid: str = Depends(_get_sid),
    ) -> TranslateResponse:
        if len(req.text) > cfg.max_text_chars:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "text_too_long",
                    "message": f"Input exceeds maximum {cfg.max_text_chars} characters.",
                },
            )
        try:
            entry = store.get_for_session(sid, req.pack_id)
        except PackExpiredError as exc:
            raise HTTPException(
                status_code=410,
                detail={
                    "code": "pack_expired",
                    "message": "Uploaded .slang pack expired from server memory due to inactivity.",
                },
            ) from exc
        except PackNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "pack_not_found", "message": f"Pack '{req.pack_id}' was not found."},
            ) from exc

        return await _run_translation(
            entry=entry,
            sid=sid,
            client_ip=_client_ip(request, cfg.trust_proxy_headers),
            text=req.text,
            source_lang=req.source_lang,
            target_lang=req.target_lang,
            register=req.target_register,
            disambiguation_mode=req.disambiguation_mode,
            manual_tags=req.manual_tags,
            include_ipa=req.include_ipa,
        )

    @app.post("/api/translate/file", response_model=TranslateResponse)
    async def api_translate_file(
        request: Request,
        file: UploadFile = File(...),
        pack_id: str = Form(...),
        source_lang: str = Form(...),
        target_lang: str = Form(...),
        target_register: str | None = Form(None, alias="register"),
        disambiguation_mode: Literal["auto_review", "interactive"] = Form("auto_review"),
        manual_tags_json: str = Form("{}"),
        include_ipa: bool = Form(False),
        sid: str = Depends(_get_sid),
    ) -> TranslateResponse:
        max_bytes = cfg.max_file_upload_mb * 1024 * 1024
        raw = await file.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "file_too_large",
                    "message": f"Uploaded text file exceeds {cfg.max_file_upload_mb} MB limit.",
                },
            )
        try:
            text_content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_encoding", "message": "Uploaded text file must be valid UTF-8 plain text."},
            ) from exc

        if len(text_content) > cfg.max_text_chars:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "text_too_long",
                    "message": f"Text file content exceeds maximum {cfg.max_text_chars} characters.",
                },
            )

        try:
            parsed_tags = json.loads(manual_tags_json or "{}")
            if not isinstance(parsed_tags, dict):
                raise ValueError("manual_tags_json must be a JSON object")
            clean_tags = {str(k): str(v) for k, v in parsed_tags.items()}
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_manual_tags", "message": str(exc)},
            ) from exc

        eff_reg: LexicalRegister | None = None
        if target_register and target_register.strip():
            reg_low = target_register.strip().lower()
            if reg_low == "informal":
                reg_low = "colloquial"
            if reg_low not in _VALID_REGISTERS:
                raise HTTPException(
                    status_code=400,
                    detail={"code": "invalid_register", "message": f"Invalid register '{target_register}'."},
                )
            eff_reg = reg_low  # type: ignore[assignment]

        try:
            entry = store.get_for_session(sid, pack_id)
        except PackExpiredError as exc:
            raise HTTPException(
                status_code=410,
                detail={
                    "code": "pack_expired",
                    "message": "Uploaded .slang pack expired from server memory due to inactivity.",
                },
            ) from exc
        except PackNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "pack_not_found", "message": f"Pack '{pack_id}' was not found."},
            ) from exc

        return await _run_translation(
            entry=entry,
            sid=sid,
            client_ip=_client_ip(request, cfg.trust_proxy_headers),
            text=text_content,
            source_lang=source_lang,
            target_lang=target_lang,
            register=eff_reg,
            disambiguation_mode=disambiguation_mode,
            manual_tags=clean_tags,
            include_ipa=include_ipa,
            filename=(file.filename or "input.txt"),
        )

    static_dir = cfg.static_dir
    if static_dir is not None and (static_dir / "index.html").exists():
        assets_dir = static_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def _serve_spa(full_path: str) -> Response:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (static_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and static_dir.resolve() in candidate.parents
            ):
                if candidate.name == "index.html":
                    return FileResponse(
                        candidate,
                        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
                    )
                return FileResponse(candidate)
            return FileResponse(
                static_dir / "index.html",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )

    return app
