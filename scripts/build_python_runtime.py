"""Build a standalone, relocatable Python 3.13 + uv + pre-baked dictionary runtime for StrangeLang Translator Desktop."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

_EN_CORE_WEB_MD_WHEEL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl"
)


def _find_uv_binary() -> Path:
    env_uv = os.environ.get("STRANGELANG_UV_BIN", "").strip()
    if env_uv and Path(env_uv).is_file():
        return Path(env_uv)
    found = shutil.which("uv")
    if found:
        return Path(found)
    if sys.platform == "win32":
        local_app = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        for cand in [
            local_app / "Microsoft" / "WinGet" / "Links" / "uv.exe",
            *local_app.glob("Microsoft/WinGet/Packages/astral-sh.uv*/uv.exe"),
            Path.home() / ".cargo" / "bin" / "uv.exe",
        ]:
            if cand.is_file():
                return cand
    raise FileNotFoundError("Could not locate 'uv' binary on PATH or standard install locations.")


def _find_bundled_python(python_root: Path) -> Path:
    if sys.platform == "win32":
        matches = [
            p for p in python_root.glob("*/python.exe")
            if p.is_file() and not p.parent.is_symlink()
        ]
    else:
        matches = [
            p for p in python_root.glob("*/bin/python3")
            if p.is_file() and not p.parent.parent.is_symlink()
        ]
    if not matches:
        raise FileNotFoundError(f"Could not find installed Python interpreter under {python_root}")
    # Prefer longest concrete version directory name (e.g. cpython-3.13.18-...)
    matches.sort(key=lambda p: len(str(p)), reverse=True)
    return matches[0]


def _prune_bloat(site_packages: Path, python_dir: Path) -> None:
    for cache_dir in list(site_packages.rglob("__pycache__")):
        shutil.rmtree(cache_dir, ignore_errors=True)
    for test_dir in list(site_packages.glob("*/tests")) + list(site_packages.glob("*/test")):
        if test_dir.is_dir():
            shutil.rmtree(test_dir, ignore_errors=True)
    for opt_dir in [
        python_dir / "Lib" / "test",
        python_dir / "Lib" / "idlelib",
        python_dir / "Lib" / "tkinter",
        python_dir / "Lib" / "turtledemo",
        python_dir / "tcl",
    ]:
        if opt_dir.exists():
            shutil.rmtree(opt_dir, ignore_errors=True)


def build_translator_runtime(translator_root: Path, output_dir: Path) -> None:
    uv_bin = _find_uv_binary()
    print(f"Using uv: {uv_bin}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    py_install_root = output_dir / "_py_raw"
    subprocess.run(
        [str(uv_bin), "python", "install", "3.13", "--no-bin", "--install-dir", str(py_install_root)],
        check=True,
    )
    raw_python = _find_bundled_python(py_install_root)
    raw_py_home = raw_python.parent.parent if sys.platform != "win32" else raw_python.parent
    python_dir = output_dir / "python"
    shutil.copytree(raw_py_home, python_dir, symlinks=False)
    shutil.rmtree(py_install_root, ignore_errors=True)

    bundled_python = (
        python_dir / "python.exe"
        if sys.platform == "win32"
        else python_dir / "bin" / "python3"
    )
    assert bundled_python.is_file(), f"Missing bundled python at {bundled_python}"

    uv_dir = output_dir / "uv"
    uv_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(uv_bin, uv_dir / uv_bin.name)

    site_packages = output_dir / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(uv_bin),
            "pip",
            "install",
            "--python",
            str(bundled_python),
            "--target",
            str(site_packages),
            f"{translator_root}[web]",
            _EN_CORE_WEB_MD_WHEEL,
        ],
        check=True,
    )

    frontend_dist = translator_root / "frontend" / "dist"
    if not (frontend_dist / "index.html").is_file():
        raise FileNotFoundError(
            f"Built translator frontend missing at {frontend_dist}; run npm run build first."
        )
    shutil.copytree(frontend_dist, output_dir / "frontend-dist")

    dict_cache = output_dir / "dict-cache"
    dict_cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site_packages)
    subprocess.run(
        [
            str(bundled_python),
            "-m",
            "strangelang_translator.cli",
            "prebake-dicts",
            "--cache-dir",
            str(dict_cache),
        ],
        env=env,
        check=True,
    )

    _prune_bloat(site_packages, python_dir)
    total_mb = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Built Translator relocatable runtime at {output_dir} ({total_mb:.1f} MB unpacked)")


def main() -> int:
    translator_root = Path(__file__).resolve().parents[1]
    default_out = translator_root / "desktop" / "src-tauri" / "resources" / "python-runtime"
    parser = argparse.ArgumentParser(description="Build relocatable Translator Python runtime.")
    parser.add_argument("--output-dir", type=Path, default=default_out)
    args = parser.parse_args()
    build_translator_runtime(translator_root, args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
