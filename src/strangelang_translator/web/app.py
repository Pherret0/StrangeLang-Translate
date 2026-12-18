"""FastAPI web application for the standalone BSD-3-Clause StrangeLang Web Translator."""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from strangelang_translator import __version__
from strangelang_translator.models.lexicon import LexicalRegister
from strangelang_translator.pack.loader import SecurityError
from strangelang_translator.translation.parsers import peek_spacy_backend
from strangelang_translator.web.config import TranslatorWebConfig
from strangelang_translator.web.pack_store import (
    LoadedPackEntry,
    PackExpiredError,
    PackNotFoundError,
    PackStore,
    available_registers_for_state,
)
from strangelang_translator.web.rate_limit import KaikkiRateLimiter
from strangelang_translator.web.schemas import (
    HealthResponse,
    LanguageSummary,
    PacksListResponse,
    PackSummary,
    TranslateRequest,
    TranslateResponse,
    TranslatorCapabilitiesResponse,
)

_SESSION_COOKIE = "sl_session"
_VALID_REGISTERS: set[str] = {"neutral", "formal", "informal", "conservative", "archaic"}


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
    config: TranslatorWebConfig | None = None,
    *,
    pack_store: PackStore | None = None,
    rate_limiter: KaikkiRateLimiter | None = None,
) -> FastAPI:
    """Create and configure the standalone StrangeLang Web Translator FastAPI app."""
    cfg = config or TranslatorWebConfig.from_env()
    store = pack_store or PackStore(cfg)
    limiter = rate_limiter or KaikkiRateLimiter(
        session_limit=cfg.kaikki_session_rate_limit,
        ip_limit=cfg.kaikki_ip_rate_limit,
        global_rps=cfg.kaikki_global_rps,
    )
    trans_semaphore = asyncio.Semaphore(cfg.max_concurrent_translations)

    app = FastAPI(
        title="StrangeLang Web Translator",
        version=__version__,
        docs_url=None,
        redoc_url=None,
    )
    app.state.config = cfg
    app.state.pack_store = store
    app.state.rate_limiter = limiter

    @app.middleware("http")
    async def _session_and_security_middleware(request: Request, call_next: Any) -> Response:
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

    @app.get("/api/config", response_model=TranslatorCapabilitiesResponse)
    async def api_config() -> TranslatorCapabilitiesResponse:
        mounted = bool(cfg.kaikki_offline_db is not None and cfg.kaikki_offline_db.exists())
        return TranslatorCapabilitiesResponse(
            allow_pack_upload=cfg.allow_pack_upload,
            max_text_chars=cfg.max_text_chars,
            max_file_upload_mb=cfg.max_file_upload_mb,
            max_pack_upload_mb=cfg.max_pack_upload_mb,
            pack_idle_ttl_seconds=cfg.pack_idle_ttl_seconds,
            kaikki_offline_mounted=mounted,
            live_kaikki_enabled=cfg.enable_live_kaikki,
            parser_model=cfg.spacy_model,
            parser_backend=peek_spacy_backend(cfg.spacy_model, cfg.trf_backend),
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
        if not removed:
            raise HTTPException(
                status_code=404,
                detail={"code": "pack_not_found", "message": f"Ephemeral pack '{pack_id}' not found."},
            )
        return JSONResponse({"deleted": pack_id})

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
