"""Tests for compacted Kaikki SQLite index, licence boundaries, 3-tier rate limiter, and /api/metrics."""

from __future__ import annotations

import gzip
import io
import json
import logging
import shutil
import urllib.error
from pathlib import Path

from fastapi.testclient import TestClient

from strangelang_translator import cli as translator_cli
from strangelang_translator.runtime import lexicon_cache
from strangelang_translator.runtime.kaikki_index import KaikkiOfflineIndex, build_kaikki_sqlite_index
from strangelang_translator.web.app import create_app
from strangelang_translator.web.config import TranslatorWebConfig
from strangelang_translator.web.rate_limit import KaikkiRateLimiter

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_build_kaikki_sqlite_index_and_licence_gating(tmp_path: Path):
    records = [
        {
            "lang_code": "en",
            "word": "galimatias",
            "pos": "noun",
            "sounds": [{"ipa": "/ɡælɪˈmeɪʃəs/", "tags": ["Received-Pronunciation"]}],
            "senses": [],
        },
        {
            "lang_code": "fr",
            "word": "bonjour",
            "pos": "intj",
            "sounds": [{"ipa": "/bɔ̃.ʒuʁ/"}],
        },
        {
            "lang_code": "en",
            "word": "shew",
            "pos": "verb",
            "senses": [{"alt_of": [{"word": "show"}]}],
        },
    ]
    gz_path = tmp_path / "kaikki_sample.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    db_path = tmp_path / "kaikki_en.sqlite"
    stats = build_kaikki_sqlite_index(gz_path, db_path)
    assert stats["lines_read"] == 3
    assert stats["entries_written"] == 2  # French entry filtered out

    idx = KaikkiOfflineIndex(db_path)
    try:
        ipa = idx.lookup_ipa("galimatias", pos="NOUN")
        assert ipa == ["g", "æ", "l", "ɪ", "m", "e", "j", "ʃ", "ə", "s"]
        assert idx.lookup_ipa("bonjour") is None
        meta = idx.lookup_meta("shew")
        assert meta is not None and "show" in meta["alt_of"]
    finally:
        idx.close()

    # Build two identical server packs: one allow_sharealike, one permissive_only
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    shutil.copy2(_FIXTURES_DIR / "english_sa.slang", packs_dir / "sa.slang")
    shutil.copy2(_FIXTURES_DIR / "english_perm.slang", packs_dir / "perm.slang")

    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=cache_dir,
        kaikki_offline_db=db_path,
        enable_live_kaikki=False,
    )
    client = TestClient(create_app(cfg))

    cap_res = client.get("/api/config")
    assert cap_res.status_code == 200
    assert cap_res.json()["kaikki_offline_mounted"] is True

    # ShareAlike pack resolves 'galimatias' from offline Kaikki DB (includes ʃ & æ, distinct from fallback G2P!)
    r_sa = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:sa",
            "source_lang": "english",
            "target_lang": "proto",
            "text": "I saw a galimatias.",
            "include_ipa": True,
        },
    )
    assert r_sa.status_code == 200
    assert "gælɪmejʃəs" in (r_sa.json()["ipa"] or "")

    # Permissive-only pack MUST ignore mounted CC BY-SA 4.0 index completely!
    r_perm = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:perm",
            "source_lang": "english",
            "target_lang": "proto",
            "text": "I saw a galimatias.",
            "include_ipa": True,
        },
    )
    assert r_perm.status_code == 200
    assert "gælɪmejʃəs" not in (r_perm.json()["ipa"] or "")


def test_three_tier_rate_limiter_json_logs_notice_and_metrics_auth(tmp_path: Path, monkeypatch):
    # Capture structured JSON stdout logs from rate limiter
    log_stream = io.StringIO()
    test_logger = logging.getLogger("test_rl_logger")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(logging.StreamHandler(log_stream))
    test_logger.propagate = False

    now = [100.0]
    limiter = KaikkiRateLimiter(
        session_limit=2,
        ip_limit=3,
        global_rps=10.0,
        clock=lambda: now[0],
        logger=test_logger,
    )

    # Layer 1 (session) isolates users sharing the same VPN IP!
    assert limiter.check_and_consume("sess_1", "203.0.113.5", "p1", "w1") == (True, None)
    assert limiter.check_and_consume("sess_1", "203.0.113.5", "p1", "w2") == (True, None)
    assert limiter.check_and_consume("sess_1", "203.0.113.5", "p1", "w3") == (False, "session")
    # Different session on the SAME VPN IP still allowed until IP cap (3 total)!
    assert limiter.check_and_consume("sess_2", "203.0.113.5", "p1", "w4") == (True, None)
    # 4th call from sess_3 on same IP hits IP cap!
    assert limiter.check_and_consume("sess_3", "203.0.113.5", "p1", "w5") == (False, "ip")

    # Layer 3 global cap
    now[0] += 100.0
    limiter_g = KaikkiRateLimiter(session_limit=10, ip_limit=10, global_rps=1.0, clock=lambda: now[0], logger=test_logger)
    assert limiter_g.check_and_consume("s1", "1.1.1.1", "p1", "a") == (True, None)
    assert limiter_g.check_and_consume("s1", "1.1.1.1", "p1", "b") == (False, "global")

    logged_events = [json.loads(ln) for ln in log_stream.getvalue().splitlines() if ln.strip()]
    assert [e["tier"] for e in logged_events] == ["session", "ip", "global"]
    assert all(e["event"] == "kaikki_rate_limit_hit" and e["fallback"] == "cmudict" for e in logged_events)

    # Full app integration: hitting session cap returns graceful CMUdict/fallback + user notice + /api/metrics auth
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Provide tiny local CMUdict so fallback succeeds offline smoothly
    (cache_dir / "cmudict.dict").write_text("zephyrus Z EH1 F ER0 AH0 S\n", encoding="utf-8")

    shutil.copy2(_FIXTURES_DIR / "english_sa.slang", packs_dir / "rl.slang")

    monkeypatch.setattr(lexicon_cache, "network_allowed", lambda allow_network=True: bool(allow_network))
    monkeypatch.setattr(
        lexicon_cache,
        "_download_bytes",
        lambda url, timeout=10.0: (_ for _ in ()).throw(urllib.error.URLError("blocked in test")),
    )

    api_limiter = KaikkiRateLimiter(session_limit=0, ip_limit=10, global_rps=10.0, logger=test_logger)
    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=cache_dir,
        enable_live_kaikki=True,
        admin_metrics_token="secret-admin-tok",
    )
    app = create_app(cfg, rate_limiter=api_limiter)
    client = TestClient(app)

    r_tr = client.post(
        "/api/translate",
        json={
            "pack_id": "srv:rl",
            "source_lang": "english",
            "target_lang": "proto",
            "text": "I saw a zephyrus.",
            "include_ipa": True,
        },
    )
    assert r_tr.status_code == 200
    body = r_tr.json()
    assert "zephyrus" in body["rate_limited_words"]
    assert body["rate_limit_notice"] is not None
    assert "rate cap" in body["rate_limit_notice"]

    # /api/metrics auth checks
    assert client.get("/api/metrics").status_code == 401
    assert client.get("/api/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    m_res = client.get("/api/metrics", headers={"Authorization": "Bearer secret-admin-tok"})
    assert m_res.status_code == 200
    assert m_res.json()["rate_limiter"]["hits_by_tier"]["session"] >= 1

    # /api/metrics disabled (404) when ADMIN_METRICS_TOKEN unset
    no_tok_client = TestClient(create_app(TranslatorWebConfig(packs_dir=packs_dir, cache_dir=cache_dir)))
    assert no_tok_client.get("/api/metrics").status_code == 404


def test_build_kaikki_raw_dump_skips_redirects_and_reports_progress(tmp_path: Path, capsys):
    raw_records = [
        {"pos": "soft-redirect", "title": "colour", "redirects": ["color"]},
        {"lang_code": "fr", "word": "bonjour", "pos": "intj", "sounds": [{"ipa": "/bɔ̃.ʒuʁ/"}]},
        {"lang_code": "de", "word": "hallo", "pos": "intj", "sounds": [{"ipa": "/ˈhalo/"}]},
        {
            "lang_code": "en",
            "word": "galimatias",
            "pos": "noun",
            "sounds": [{"ipa": "/ɡælɪˈmeɪʃəs/", "tags": ["Received-Pronunciation"]}],
            "senses": [],
        },
    ]
    raw_gz = tmp_path / "raw-wiktextract-data.jsonl.gz"
    with gzip.open(raw_gz, "wt", encoding="utf-8") as fh:
        for rec in raw_records:
            fh.write(json.dumps(rec) + "\n")

    db_path = tmp_path / "kaikki_raw_en.sqlite"
    rc = translator_cli.main(
        [
            "build-kaikki-index",
            "--input",
            str(raw_gz),
            "--output",
            str(db_path),
            "--progress-every",
            "2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Scanning " in out
    assert "scanned 2 lines (" in out
    assert "scanned 4 lines (" in out
    assert "Built Kaikki SQLite index ->" in out
    assert "lines=4, entries=1" in out

    idx = KaikkiOfflineIndex(db_path)
    try:
        assert idx.lookup_ipa("galimatias", pos="NOUN") == ["g", "æ", "l", "ɪ", "m", "e", "j", "ʃ", "ə", "s"]
        assert idx.lookup_ipa("bonjour") is None
    finally:
        idx.close()


def test_offline_kaikki_compound_lookup_and_stale_snapshot_alerts(tmp_path: Path, monkeypatch):
    # Offline index has 'quicksilver' constituents ('quick' & 'silver') and 'galimatias',
    # but NOT 'neologism' (will miss SQLite -> resolve live) or 'zzzznonword' (live 404).
    records = [
        {
            "lang_code": "en",
            "word": "galimatias",
            "pos": "noun",
            "sounds": [{"ipa": "/ɡælɪˈmeɪʃəs/", "tags": ["Received-Pronunciation"]}],
        },
        {
            "lang_code": "en",
            "word": "zither",
            "pos": "noun",
            "sounds": [{"ipa": "/ˈzɪðə/", "tags": ["Received-Pronunciation"]}],
        },
        {
            "lang_code": "en",
            "word": "wood",
            "pos": "noun",
            "sounds": [{"ipa": "/wʊd/", "tags": ["Received-Pronunciation"]}],
        },
    ]
    gz_path = tmp_path / "kaikki_sub.jsonl.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    db_path = tmp_path / "kaikki_en.sqlite"
    build_kaikki_sqlite_index(gz_path, db_path)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "britfone.main.3.0.1.csv").write_text("", encoding="utf-8")
    (cache_dir / "cmudict.dict").write_text("", encoding="utf-8")

    # 1. _lookup_local_only and _resolve_closed_compound use mounted SQLite index cleanly offline
    res_sa = lexicon_cache.PronunciationResolver(
        licence_policy="allow_sharealike",
        cache_dir=cache_dir,
        allow_network=False,
        kaikki_offline_db=db_path,
    )
    try:
        ipa_loc, src_loc = res_sa._lookup_local_only("zither", pos="NOUN")
        assert src_loc == "wiktionary_rp" and ipa_loc == ["z", "ɪ", "ð", "ə"]
        ipa_comp, src_comp = res_sa._resolve_closed_compound("zitherwood")
        assert src_comp == "wiktionary_rp" and ipa_comp == ["z", "ɪ", "ð", "ə", "w", "ʊ", "d"]
    finally:
        res_sa.close()

    res_perm = lexicon_cache.PronunciationResolver(
        licence_policy="permissive_only",
        cache_dir=cache_dir,
        allow_network=False,
        kaikki_offline_db=db_path,
    )
    try:
        ipa_p, src_p = res_perm._lookup_local_only("zither", pos="NOUN")
        assert src_p == "fallback_g2p" and ipa_p is None
    finally:
        res_perm.close()

    # 2. Stale-snapshot telemetry in Web Translator:
    #    live hit on 'neologism' triggers stale log + metrics hint; live 404 on 'zzzznonword' does NOT.
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    shutil.copy2(_FIXTURES_DIR / "english_sa.slang", packs_dir / "stale.slang")

    def _fake_download(url: str, timeout: float = 10.0) -> bytes:
        if "neologism" in url:
            rec = {
                "lang_code": "en",
                "word": "neologism",
                "pos": "noun",
                "sounds": [{"ipa": "/niːˈɒlədʒɪzəm/", "tags": ["Received-Pronunciation"]}],
                "senses": [],
            }
            return (json.dumps(rec) + "\n").encode("utf-8")
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(lexicon_cache, "network_allowed", lambda allow_network=True: bool(allow_network))
    monkeypatch.setattr(lexicon_cache, "_download_bytes", _fake_download)

    log_stream = io.StringIO()
    test_logger = logging.getLogger("test_stale_logger")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(logging.StreamHandler(log_stream))
    test_logger.propagate = False

    api_limiter = KaikkiRateLimiter(logger=test_logger)
    cfg = TranslatorWebConfig(
        packs_dir=packs_dir,
        cache_dir=cache_dir,
        kaikki_offline_db=db_path,
        enable_live_kaikki=True,
        admin_metrics_token="stale-admin-tok",
    )
    app = create_app(cfg, rate_limiter=api_limiter)
    client = TestClient(app)
    try:
        # First, genuine 404 must NOT trigger stale alert
        r_404 = client.post(
            "/api/translate",
            json={
                "pack_id": "srv:stale",
                "source_lang": "english",
                "target_lang": "proto",
                "text": "I saw a zzzznonword.",
            },
        )
        assert r_404.status_code == 200
        m0 = client.get("/api/metrics", headers={"Authorization": "Bearer stale-admin-tok"}).json()
        assert m0["kaikki_offline"]["mounted"] is True
        assert m0["kaikki_offline"]["stale_hits"] == 0
        assert m0["kaikki_offline"]["update_recommended"] is False

        # Second, offline miss + live hit on 'neologism' MUST log and flag update_recommended
        r_hit = client.post(
            "/api/translate",
            json={
                "pack_id": "srv:stale",
                "source_lang": "english",
                "target_lang": "proto",
                "text": "I coined a neologism.",
                "include_ipa": True,
            },
        )
        assert r_hit.status_code == 200
        assert "niːɒləd͡ʒɪzəm" in (r_hit.json()["ipa"] or "")

        events = [json.loads(ln) for ln in log_stream.getvalue().splitlines() if ln.strip()]
        stale_events = [e for e in events if e.get("event") == "kaikki_offline_stale_miss"]
        assert stale_events and stale_events[0]["word"] == "neologism"
        assert stale_events[0]["offline_db"] == "kaikki_en.sqlite"

        m1 = client.get("/api/metrics", headers={"Authorization": "Bearer stale-admin-tok"}).json()
        assert m1["kaikki_offline"]["stale_hits"] >= 1
        assert "neologism" in m1["kaikki_offline"]["sample_words"]
        assert m1["kaikki_offline"]["update_recommended"] is True
        assert m1["kaikki_offline"]["hint"]
    finally:
        for entry in app.state.pack_store._server_packs.values():
            entry.service.pronunciation_resolver.close()
