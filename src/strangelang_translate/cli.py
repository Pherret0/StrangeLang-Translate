"""Lightweight stdlib CLI for serving StrangeLang Translate and managing offline caches."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

from strangelang_translate.runtime.kaikki_index import build_kaikki_sqlite_index
from strangelang_translate.runtime.lexicon_cache import prebake_permissive_dictionaries


def _bind_server_socket(host: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    sock.setblocking(False)
    return sock


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            "Error: web dependencies are not installed. Install with: pip install strangelang-translate[web]",
            file=sys.stderr,
        )
        return 1

    if args.packs_dir:
        os.environ["STRANGELANG_PACKS_DIR"] = str(args.packs_dir)
    if args.kaikki_offline_db:
        os.environ["KAIKKI_OFFLINE_DB"] = str(args.kaikki_offline_db)
    if args.allow_pack_upload is not None:
        os.environ["ALLOW_PACK_UPLOAD"] = "true" if args.allow_pack_upload else "false"
    if args.pack_idle_ttl is not None:
        os.environ["PACK_IDLE_TTL_SECONDS"] = str(args.pack_idle_ttl)
    if args.static_dir:
        os.environ["STRANGELANG_STATIC_DIR"] = str(args.static_dir)
    if args.spacy_model:
        os.environ["STRANGELANG_SPACY_MODEL"] = str(args.spacy_model)
    if args.trf_backend:
        os.environ["STRANGELANG_TRF_BACKEND"] = str(args.trf_backend)

    if args.print_ready_json or args.port == 0:
        if args.print_ready_json:
            print(
                json.dumps(
                    {
                        "event": "startup_progress",
                        "percent": 45,
                        "message": "Loading translation engine…",
                    }
                ),
                flush=True,
            )

    from strangelang_translate.runtime.desktop_runtime import activate_parser_overlay

    activate_parser_overlay()

    from strangelang_translate.web.app import create_app
    from strangelang_translate.web.config import TranslateWebConfig

    cfg = TranslateWebConfig.from_env()
    if args.local_desktop:
        cfg.local_desktop_mode = True
    if args.token:
        cfg.session_token = str(args.token)
    if args.open_pack:
        cfg.initial_pack_paths.extend(Path(p) for p in args.open_pack)
    cfg.prewarm_parser = os.environ.get("STRANGELANG_PREWARM_PARSER", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }

    app = create_app(config=cfg)
    if args.print_ready_json or args.port == 0:
        if args.print_ready_json:
            print(
                json.dumps(
                    {
                        "event": "startup_progress",
                        "percent": 80,
                        "message": "Binding local server…",
                    }
                ),
                flush=True,
            )
        sock = _bind_server_socket(args.host, int(args.port))
        bound_port = int(sock.getsockname()[1])
        if args.print_ready_json:
            print(
                json.dumps(
                    {
                        "port": bound_port,
                        "token": cfg.session_token or "",
                        "pid": os.getpid(),
                    }
                ),
                flush=True,
            )
        uv_cfg = uvicorn.Config(app, host=args.host, port=bound_port, log_level="info")
        uvicorn.Server(uv_cfg).run(sockets=[sock])
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_build_kaikki_index(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.exists():
        print(f"Error: input Kaikki dump not found: {in_path}", file=sys.stderr)
        return 1
    out_path = Path(args.output)
    interval = max(0, int(args.progress_every))
    t0 = time.monotonic()
    print(f"Scanning {in_path} -> {out_path} ...", flush=True)

    def _on_progress(lines_read: int, entries_kept: int) -> None:
        elapsed = time.monotonic() - t0
        print(
            f"  scanned {lines_read:,} lines ({entries_kept:,} English entries kept, {elapsed:.1f}s)...",
            flush=True,
        )

    stats = build_kaikki_sqlite_index(
        in_path,
        out_path,
        progress_callback=_on_progress if interval > 0 else None,
        progress_interval=interval,
    )
    elapsed_total = time.monotonic() - t0
    print(
        f"Built Kaikki SQLite index -> {out_path} in {elapsed_total:.1f}s "
        f"(lines={stats['lines_read']}, entries={stats['entries_written']}, "
        f"ipa={stats['ipa_entries']}, meta={stats['meta_entries']})"
    )
    return 0


def _cmd_prebake_dicts(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    files = prebake_permissive_dictionaries(cache_dir=cache_dir)
    print(f"Pre-baked {len(files)} permissive dictionary cache files: {sorted(files.keys())}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="strangelang-translate",
        description="StrangeLang Translate — standalone open-source web/desktop server & offline index CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the standalone StrangeLang Translate HTTP server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 inside containers).")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    p_serve.add_argument("--packs-dir", type=Path, default=None, help="Directory of server-hosted .slang packs.")
    p_serve.add_argument("--kaikki-offline-db", type=Path, default=None, help="Optional compacted kaikki_en.sqlite DB.")
    p_serve.add_argument(
        "--allow-pack-upload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow/disallow visitor ephemeral .slang uploads.",
    )
    p_serve.add_argument("--pack-idle-ttl", type=int, default=None, help="Ephemeral pack idle TTL in seconds.")
    p_serve.add_argument("--static-dir", type=Path, default=None, help="Built frontend static directory.")
    p_serve.add_argument(
        "--spacy-model",
        default=None,
        help="spaCy English parser model (default en_core_web_md; optional en_core_web_trf / en_core_web_lg).",
    )
    p_serve.add_argument(
        "--trf-backend",
        default=None,
        choices=["auto", "onnx_dml", "onnx_cuda", "onnx_cpu", "pytorch"],
        help="Execution backend for en_core_web_trf (default auto: DirectML/CUDA/ONNX CPU).",
    )
    p_serve.add_argument(
        "--local-desktop",
        action="store_true",
        help="Enable local desktop features (persistent packs, parser installer, offline dictionary manager).",
    )
    p_serve.add_argument(
        "--open-pack",
        action="append",
        type=Path,
        default=[],
        help="Pre-open one or more local .slang pack paths in local desktop mode.",
    )
    p_serve.add_argument(
        "--print-ready-json",
        action="store_true",
        help="Print a single JSON readiness line with bound port and token before serving.",
    )
    p_serve.add_argument(
        "--token",
        default=None,
        help="Optional session token required for desktop localhost requests.",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_kaikki = sub.add_parser(
        "build-kaikki-index",
        help="Compact a streamed English/raw Kaikki .jsonl/.jsonl.gz dump into a small read-only SQLite index.",
    )
    p_kaikki.add_argument("--input", required=True, help="Path to raw-wiktextract-data or English Kaikki .jsonl/.jsonl.gz.")
    p_kaikki.add_argument("--output", required=True, help="Output SQLite DB path (e.g. kaikki_en.sqlite).")
    p_kaikki.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print scanning progress every N input lines (default 100000; 0 disables).",
    )
    p_kaikki.set_defaults(func=_cmd_build_kaikki_index)

    p_bake = sub.add_parser(
        "prebake-dicts",
        help="Download permissive local dictionaries (Britfone, CMUdict, WordNet 3.0) for offline container builds.",
    )
    p_bake.add_argument("--cache-dir", default=None, help="Target cache directory.")
    p_bake.set_defaults(func=_cmd_prebake_dicts)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
