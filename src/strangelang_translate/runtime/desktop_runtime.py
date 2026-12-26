"""Shared desktop runtime utilities for StrangeLang Standalone Translator and Studio.

Handles OS app-data directories, persisted desktop settings, shared relocatable
spaCy/ONNX model overlays, optional GPU/CUDA detection, background Kaikki SQLite
index building, and opt-out GitHub release update checks.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .kaikki_index import build_kaikki_sqlite_index

_ALLOWED_PARSER_MODELS: frozenset[str] = frozenset(
    {
        "en_core_web_sm",
        "en_core_web_md",
        "en_core_web_lg",
        "en_core_web_trf",
    }
)

# Direct spaCy wheel URLs matching spaCy 3.8.x series (kept aligned with pyproject.toml)
_SPACY_MODEL_VERSION = "3.8.0"
_SPACY_MODEL_WHEEL_URL: dict[str, str] = {
    model_id: (
        f"https://github.com/explosion/spacy-models/releases/download/"
        f"{model_id}-{_SPACY_MODEL_VERSION}/{model_id}-{_SPACY_MODEL_VERSION}-py3-none-any.whl"
    )
    for model_id in _ALLOWED_PARSER_MODELS
}

_TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
_PYPI_SIMPLE_INDEX = "https://pypi.org/simple"

_REGISTERED_DLL_DIRS: set[Path] = set()
_REGISTERED_DLL_HANDLES: list[Any] = []
_RUNTIME_LOCK = threading.RLock()


def get_app_data_dir(*, create: bool = True) -> Path:
    """Return the per-user StrangeLang application data directory."""
    override = os.environ.get("STRANGELANG_DATA_DIR", "").strip()
    if override:
        base = Path(override).expanduser()
    elif sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        root = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        base = root / "StrangeLang"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "StrangeLang"
    else:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        root = Path(xdg) if xdg else (Path.home() / ".local" / "share")
        base = root / "StrangeLang"
    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


def seed_bundled_dict_cache(data_dir: Path | None = None) -> Path | None:
    """Copy read-only pre-baked dictionary caches into a writable per-user cache directory."""
    bundled_raw = os.environ.get("STRANGELANG_BUNDLED_DICT_DIR", "").strip()
    if not bundled_raw:
        return None
    bundled_dir = Path(bundled_raw).expanduser()
    if not bundled_dir.is_dir():
        return None
    try:
        env_cache = os.environ.get("STRANGELANG_CACHE_DIR", "").strip()
        root = Path(data_dir) if data_dir is not None else get_app_data_dir(create=True)
        target_cache = Path(env_cache).expanduser() if env_cache else (root / "cache")
        target_cache.mkdir(parents=True, exist_ok=True)
        for src in bundled_dir.iterdir():
            if src.is_file():
                dst = target_cache / src.name
                if not dst.exists():
                    shutil.copy2(src, dst)
        os.environ.setdefault("STRANGELANG_CACHE_DIR", str(target_cache))
        return target_cache
    except OSError:
        return None


class DesktopSettings(BaseModel):
    """Persisted desktop preferences shared cleanly between local launches."""

    preferred_parser_model: str | None = None
    trf_backend: str = "auto"
    kaikki_offline_db: str | None = None
    local_pack_paths: list[str] = Field(default_factory=list)
    check_for_updates: bool = True
    dismissed_update_version: str | None = None
    ipa_chart_layout: Literal["official", "wikipedia"] = "official"
    ipa_ui_font: Literal["andika", "gentium", "system"] = "andika"
    ipa_readout_font: Literal["gentium", "andika", "system"] = "gentium"
    show_advanced_typology: bool = False
    enable_extipa: bool = False
    enable_para_ipa: bool = False
    show_rare_typology: bool = False
    enable_xsampa_input: bool = False


def _settings_path(data_dir: Path | None = None, *, create: bool = False) -> Path:
    root = Path(data_dir) if data_dir is not None else get_app_data_dir(create=create)
    return root / "desktop_settings.json"


def load_desktop_settings(data_dir: Path | None = None) -> DesktopSettings:
    """Load persisted desktop settings, returning defaults if absent or unreadable."""
    try:
        path = _settings_path(data_dir, create=False)
        if not path.is_file():
            return DesktopSettings()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return DesktopSettings.model_validate(raw)
    except (OSError, ValueError):
        return DesktopSettings()
    return DesktopSettings()


def save_desktop_settings(settings: DesktopSettings, data_dir: Path | None = None) -> Path:
    """Persist *settings* atomically to ``desktop_settings.json`` and return its path."""
    path = _settings_path(data_dir, create=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def get_parser_overlay_dir(data_dir: Path | None = None) -> Path:
    """Return the Python-versioned directory where on-demand spaCy/ONNX models are installed."""
    root = Path(data_dir) if data_dir is not None else get_app_data_dir(create=False)
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    return root / "parser_overlay" / py_tag


def _candidate_site_dirs(overlay_dir: Path) -> list[Path]:
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        overlay_dir,
        overlay_dir / "Lib" / "site-packages",
        overlay_dir / "lib" / py_ver / "site-packages",
    ]
    return [p for p in candidates if p.is_dir()]


def _register_windows_dll_dirs(site_dir: Path) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    nvidia_root = site_dir / "nvidia"
    if nvidia_root.is_dir():
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                resolved_bin = bin_dir.resolve()
                if resolved_bin not in _REGISTERED_DLL_DIRS:
                    try:
                        _REGISTERED_DLL_HANDLES.append(os.add_dll_directory(str(resolved_bin)))
                        _REGISTERED_DLL_DIRS.add(resolved_bin)
                    except OSError:
                        pass
    ort_capi = site_dir / "onnxruntime" / "capi"
    if ort_capi.is_dir():
        resolved_capi = ort_capi.resolve()
        if resolved_capi not in _REGISTERED_DLL_DIRS:
            try:
                _REGISTERED_DLL_HANDLES.append(os.add_dll_directory(str(resolved_capi)))
                _REGISTERED_DLL_DIRS.add(resolved_capi)
            except OSError:
                pass


def _refresh_plugin_entry_points() -> None:
    """Refresh cached import and ``catalogue`` entry points after overlay activation."""
    importlib.invalidate_caches()
    catalogue_mod = sys.modules.get("catalogue")
    if catalogue_mod is not None:
        try:
            catalogue_mod.AVAILABLE_ENTRY_POINTS = importlib.metadata.entry_points()
        except (ImportError, AttributeError):
            pass


def refresh_thinc_torch_compat() -> bool:
    """Refresh cached ``torch`` bindings inside already-imported ``thinc`` modules."""
    with _RUNTIME_LOCK:
        thinc_compat = sys.modules.get("thinc.compat")
        if thinc_compat is None:
            return False
        if (
            getattr(thinc_compat, "has_torch", False) is True
            and getattr(thinc_compat, "torch", None) is not None
        ):
            return True
        try:
            import torch
            import torch.utils.dlpack  # noqa: F401
            from packaging.version import Version
        except ImportError:
            return False

        has_torch_cuda_gpu = bool(torch.cuda.device_count() != 0)
        has_torch_mps = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_built()
        )
        has_torch_mps_gpu = bool(has_torch_mps and torch.backends.mps.is_available())
        torch_version = Version(str(torch.__version__))
        amp_common = getattr(getattr(torch.cuda, "amp", None), "common", None)
        amp_not_avail = (
            bool(amp_common.amp_definitely_not_available())
            if (amp_common is not None and hasattr(amp_common, "amp_definitely_not_available"))
            else True
        )
        has_torch_amp = bool(torch_version >= Version("1.9.0") and not amp_not_avail)
        has_gpu = bool(getattr(thinc_compat, "has_cupy_gpu", False) or has_torch_mps_gpu)
        updates: dict[str, Any] = {
            "torch": torch,
            "has_torch": True,
            "has_torch_cuda_gpu": has_torch_cuda_gpu,
            "has_torch_mps": has_torch_mps,
            "has_torch_mps_gpu": has_torch_mps_gpu,
            "has_torch_gpu": has_torch_cuda_gpu,
            "torch_version": torch_version,
            "has_torch_amp": has_torch_amp,
            "has_gpu": has_gpu,
        }
        thinc_compat.__dict__.update(updates)
        for name, mod in list(sys.modules.items()):
            if mod is not None and (name == "thinc" or name.startswith("thinc.")):
                mod_dict = getattr(mod, "__dict__", None)
                if not mod_dict:
                    continue
                for key, val in updates.items():
                    if key in mod_dict:
                        mod_dict[key] = val
        return True


def activate_parser_overlay(data_dir: Path | None = None) -> Path | None:
    """Ensure the shared on-demand parser overlay directory is active on ``sys.path``."""
    try:
        overlay_dir = get_parser_overlay_dir(data_dir)
        if not overlay_dir.exists():
            return None
    except OSError:
        return None
    activated: Path | None = None
    with _RUNTIME_LOCK:
        for site_dir in _candidate_site_dirs(overlay_dir):
            resolved = site_dir.resolve()
            resolved_str = str(resolved)
            if resolved_str not in sys.path:
                sys.path.insert(0, resolved_str)
            _register_windows_dll_dirs(resolved)
            if activated is None:
                activated = resolved
        _refresh_plugin_entry_points()
    return activated


def _creation_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def detect_nvidia_gpu() -> dict[str, Any]:
    """Best-effort detection of a local NVIDIA GPU via ``nvidia-smi`` without blocking."""
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        candidate = sys_root / "System32" / "nvidia-smi.exe"
        if candidate.is_file():
            exe = str(candidate)
    if not exe:
        return {"detected": False, "name": None, "driver_version": None}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.5,
            creationflags=_creation_flags(),
        )
    except (OSError, subprocess.SubprocessError):
        return {"detected": False, "name": None, "driver_version": None}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"detected": False, "name": None, "driver_version": None}
    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",", 1)]
    return {
        "detected": True,
        "name": parts[0] if parts else "NVIDIA GPU",
        "driver_version": parts[1] if len(parts) > 1 else None,
    }


def resolve_uv_binary() -> Path | None:
    """Locate the bundled or system ``uv`` executable."""
    override = os.environ.get("STRANGELANG_UV_BIN", "").strip()
    if override:
        cand = Path(override).expanduser()
        if cand.is_file():
            return cand

    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    exe_dir = Path(sys.executable).resolve().parent
    for probe in (exe_dir / uv_name, exe_dir.parent / uv_name, exe_dir.parent.parent / uv_name):
        if probe.is_file():
            return probe

    found = shutil.which("uv")
    return Path(found) if found else None


class ParserInstallJobStatus(BaseModel):
    """Live progress snapshot for an on-demand parser model installation job."""

    job_id: str
    model_id: str
    use_cuda: bool = False
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    progress: float = 0.0
    stage: str = "Queued"
    message: str = ""
    error: str | None = None
    started_at: str
    finished_at: str | None = None


InstallRunner = Callable[[list[str], Callable[[str], None]], int]


def _default_subprocess_runner(cmd: list[str], on_line: Callable[[str], None]) -> int:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_creation_flags(),
    )
    if proc.stdout is not None:
        for line in proc.stdout:
            stripped = line.strip()
            if stripped:
                on_line(stripped)
    return proc.wait()


class ParserInstallManager:
    """Background installer placing optional spaCy + ONNX models into the shared overlay."""

    def __init__(
        self,
        *,
        data_dir: Path | None = None,
        uv_resolver: Callable[[], Path | None] = resolve_uv_binary,
        runner: InstallRunner = _default_subprocess_runner,
    ) -> None:
        self._data_dir = data_dir
        self._uv_resolver = uv_resolver
        self._runner = runner
        self._lock = threading.RLock()
        self._jobs: dict[str, ParserInstallJobStatus] = {}
        self._active_job_id: str | None = None

    def get_job(self, job_id: str) -> ParserInstallJobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job is not None else None

    def list_jobs(self) -> list[ParserInstallJobStatus]:
        with self._lock:
            return [j.model_copy() for j in self._jobs.values()]

    def build_install_packages(self, model_id: str, *, use_cuda: bool = False) -> list[str]:
        if model_id not in _ALLOWED_PARSER_MODELS:
            raise ValueError(f"Unsupported parser model {model_id!r}.")
        packages: list[str] = [_SPACY_MODEL_WHEEL_URL[model_id]]
        if model_id == "en_core_web_trf":
            packages.extend(
                [
                    "torch>=2.4,<2.7",
                    "spacy-transformers>=1.3,<1.4",
                    "onnx>=1.16",
                ]
            )
            if use_cuda:
                packages.extend(
                    [
                        "onnxruntime-gpu>=1.18",
                        "nvidia-cublas-cu12",
                        "nvidia-cuda-runtime-cu12",
                        "nvidia-cudnn-cu12",
                        "nvidia-cufft-cu12",
                    ]
                )
            elif sys.platform == "win32":
                packages.append("onnxruntime-directml>=1.18")
            else:
                packages.append("onnxruntime>=1.18")
        return packages

    def start_install(
        self,
        model_id: str,
        *,
        use_cuda: bool = False,
        on_complete: Callable[[ParserInstallJobStatus], None] | None = None,
    ) -> ParserInstallJobStatus:
        if model_id not in _ALLOWED_PARSER_MODELS:
            raise ValueError(f"Unsupported parser model {model_id!r}.")
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.status in ("queued", "running"):
                    raise RuntimeError(
                        f"Another parser download ({active.model_id}) is already running."
                    )
            job_id = uuid.uuid4().hex[:12]
            job = ParserInstallJobStatus(
                job_id=job_id,
                model_id=model_id,
                use_cuda=bool(use_cuda and model_id == "en_core_web_trf"),
                status="queued",
                progress=0.05,
                stage="Preparing",
                message=f"Preparing installation of {model_id}...",
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, on_complete),
            name=f"strangelang-parser-install-{job_id}",
            daemon=True,
        )
        thread.start()
        return job.model_copy()

    def _update_job(self, job_id: str, **changes: Any) -> ParserInstallJobStatus:
        with self._lock:
            job = self._jobs[job_id]
            updated = job.model_copy(update=changes)
            self._jobs[job_id] = updated
            return updated

    def _run_job(
        self,
        job_id: str,
        on_complete: Callable[[ParserInstallJobStatus], None] | None,
    ) -> None:
        job = self.get_job(job_id)
        if job is None:
            return
        try:
            uv_bin = self._uv_resolver()
            overlay_dir = get_parser_overlay_dir(self._data_dir)
            overlay_dir.mkdir(parents=True, exist_ok=True)
            if job.model_id == "en_core_web_trf":
                for stale in list(overlay_dir.glob("onnxruntime*")):
                    if stale.is_dir():
                        shutil.rmtree(stale, ignore_errors=True)
                    elif stale.is_file():
                        stale.unlink(missing_ok=True)
            packages = self.build_install_packages(job.model_id, use_cuda=job.use_cuda)

            if uv_bin is not None:
                cmd = [
                    str(uv_bin),
                    "pip",
                    "install",
                    "--python",
                    sys.executable,
                    "--target",
                    str(overlay_dir),
                ]
                if job.model_id == "en_core_web_trf":
                    # Pull slim CPU PyTorch wheel first; ONNX Runtime handles GPU acceleration.
                    cmd.extend(
                        [
                            "--index-url",
                            _TORCH_CPU_INDEX,
                            "--extra-index-url",
                            _PYPI_SIMPLE_INDEX,
                            "--index-strategy",
                            "unsafe-best-match",
                        ]
                    )
                cmd.extend(packages)
            else:
                cmd = [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--target",
                    str(overlay_dir),
                ]
                if job.model_id == "en_core_web_trf":
                    cmd.extend(["--extra-index-url", _TORCH_CPU_INDEX])
                cmd.extend(packages)

            self._update_job(
                job_id,
                status="running",
                progress=0.15,
                stage="Downloading",
                message=f"Downloading and installing {job.model_id}...",
            )

            seen_lines = 0

            def _on_line(line: str) -> None:
                nonlocal seen_lines
                seen_lines += 1
                pct = min(0.92, 0.15 + seen_lines * 0.015)
                stage = "Installing"
                lower = line.lower()
                if "download" in lower or "fetching" in lower:
                    stage = "Downloading"
                elif "resolved" in lower or "resolving" in lower:
                    stage = "Resolving packages"
                self._update_job(job_id, progress=pct, stage=stage, message=line[:180])

            rc = self._runner(cmd, _on_line)
            if rc != 0:
                self._update_job(
                    job_id,
                    status="failed",
                    stage="Failed",
                    error=f"Installer exited with code {rc}.",
                    finished_at=datetime.now(timezone.utc).isoformat(),
                )
                return

            activate_parser_overlay(self._data_dir)
            if job.model_id == "en_core_web_trf":
                refresh_thinc_torch_compat()
            done = self._update_job(
                job_id,
                status="completed",
                progress=1.0,
                stage="Installed",
                message=f"{job.model_id} is ready to use.",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            if on_complete is not None:
                on_complete(done)
        except Exception as exc:  # noqa: BLE001 - background thread boundary records failure state
            self._update_job(
                job_id,
                status="failed",
                stage="Failed",
                error=str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None


def validate_kaikki_sqlite_db(db_path: Path) -> dict[str, Any]:
    """Verify that *db_path* is a readable Kaikki SQLite index and return summary stats."""
    resolved = Path(db_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Offline dictionary database does not exist: {resolved}")
    uri = f"{resolved.as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
        try:
            cols = {
                str(row[1]).lower()
                for row in conn.execute("PRAGMA table_info(entries)").fetchall()
            }
            if not {"word", "pos", "ipa"}.issubset(cols):
                raise ValueError(
                    "Selected SQLite file is missing required Kaikki 'entries' columns (word, pos, ipa)."
                )
            row = conn.execute("SELECT COUNT(*) FROM entries").fetchone()
            entry_count = int(row[0]) if row else 0
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Invalid SQLite offline dictionary ({exc}).") from exc

    return {
        "valid": True,
        "path": str(resolved),
        "entry_count": entry_count,
        "size_bytes": resolved.stat().st_size,
    }


class KaikkiBuildJobStatus(BaseModel):
    """Live progress snapshot for building a Kaikki SQLite index from a JSONL dump."""

    job_id: str
    input_path: str
    output_path: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    rows_scanned: int = 0
    entries_written: int = 0
    message: str = ""
    error: str | None = None
    started_at: str
    finished_at: str | None = None


class KaikkiIndexManager:
    """Runs ``build_kaikki_sqlite_index`` asynchronously for desktop UI modals."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, KaikkiBuildJobStatus] = {}
        self._active_job_id: str | None = None

    def get_job(self, job_id: str) -> KaikkiBuildJobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job is not None else None

    def start_build(
        self,
        input_path: Path,
        output_path: Path,
        *,
        on_complete: Callable[[KaikkiBuildJobStatus], None] | None = None,
    ) -> KaikkiBuildJobStatus:
        resolved_in = Path(input_path).expanduser().resolve()
        if not resolved_in.is_file():
            raise FileNotFoundError(f"Kaikki dump file does not exist: {resolved_in}")
        resolved_out = Path(output_path).expanduser().resolve()
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active.status in ("queued", "running"):
                    raise RuntimeError("An offline dictionary build is already in progress.")
            job_id = uuid.uuid4().hex[:12]
            job = KaikkiBuildJobStatus(
                job_id=job_id,
                input_path=str(resolved_in),
                output_path=str(resolved_out),
                status="queued",
                message="Queued offline dictionary build...",
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, resolved_in, resolved_out, on_complete),
            name=f"strangelang-kaikki-build-{job_id}",
            daemon=True,
        )
        thread.start()
        return job.model_copy()

    def _update_job(self, job_id: str, **changes: Any) -> KaikkiBuildJobStatus:
        with self._lock:
            job = self._jobs[job_id]
            updated = job.model_copy(update=changes)
            self._jobs[job_id] = updated
            return updated

    def _run_job(
        self,
        job_id: str,
        input_path: Path,
        output_path: Path,
        on_complete: Callable[[KaikkiBuildJobStatus], None] | None,
    ) -> None:
        try:
            self._update_job(
                job_id,
                status="running",
                message=f"Indexing {input_path.name}...",
            )

            def _progress(scanned: int, written: int) -> None:
                self._update_job(
                    job_id,
                    rows_scanned=scanned,
                    entries_written=written,
                    message=f"Scanned {scanned:,} rows ({written:,} English entries indexed)...",
                )

            stats = build_kaikki_sqlite_index(
                input_path,
                output_path,
                progress_callback=_progress,
                progress_interval=25_000,
            )
            done = self._update_job(
                job_id,
                status="completed",
                rows_scanned=int(stats.get("lines_read", stats.get("rows_scanned", 0))),
                entries_written=int(stats.get("entries_written", 0)),
                message=(
                    f"Indexed {int(stats.get('entries_written', 0)):,} English entries "
                    f"into {output_path.name}."
                ),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            if on_complete is not None:
                on_complete(done)
        except Exception as exc:  # noqa: BLE001 - background thread boundary records failure state
            self._update_job(
                job_id,
                status="failed",
                error=str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None


class UpdateCheckResult(BaseModel):
    """Result of an opt-out GitHub release check."""

    checked: bool
    update_available: bool
    current_version: str
    latest_version: str | None = None
    release_url: str | None = None
    notes_summary: str | None = None
    error: str | None = None


_SEMVER_RE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)")


def _parse_semver_tuple(version: str) -> tuple[int, int, int] | None:
    match = _SEMVER_RE.search(version.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def check_github_release_update(
    current_version: str,
    repo: str | None,
    *,
    timeout: float = 4.0,
) -> UpdateCheckResult:
    """Check GitHub ``releases/latest`` for a newer release without raising on failure."""
    if not repo:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=current_version,
        )
    if os.environ.get("STRANGELANG_OFFLINE", "").strip() in ("1", "true", "yes"):
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=current_version,
            error="Offline mode active.",
        )

    url = (
        repo
        if repo.startswith(("https://", "http://"))
        else f"https://api.github.com/repos/{repo}/releases/latest"
    )
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "StrangeLang-Desktop/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return UpdateCheckResult(
            checked=False,
            update_available=False,
            current_version=current_version,
            error=str(exc),
        )

    tag_name = str(payload.get("tag_name") or "").strip()
    release_url = str(payload.get("html_url") or "").strip() or None
    body = str(payload.get("body") or "").strip()
    first_para = body.splitlines()[0][:240] if body else None
    cur_tuple = _parse_semver_tuple(current_version)
    lat_tuple = _parse_semver_tuple(tag_name)
    is_newer = bool(cur_tuple and lat_tuple and lat_tuple > cur_tuple)
    return UpdateCheckResult(
        checked=True,
        update_available=is_newer,
        current_version=current_version,
        latest_version=tag_name.lstrip("v") or None,
        release_url=release_url,
        notes_summary=first_para,
    )
