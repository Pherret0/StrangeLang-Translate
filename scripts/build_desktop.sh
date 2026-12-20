#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRANSLATE_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
FRONTEND_DIR="$TRANSLATE_ROOT/frontend"
DESKTOP_DIR="$TRANSLATE_ROOT/desktop"

UNAME_S="$(uname -s)"
case "$UNAME_S" in
  Darwin)
    BUNDLES="dmg"
    ;;
  Linux)
    BUNDLES="deb,appimage"
    ;;
  *)
    echo "Unsupported POSIX OS '$UNAME_S'; use scripts/build_desktop.ps1 on Windows." >&2
    exit 1
    ;;
esac

echo "==> 1/3 Building Translate frontend..."
pushd "$FRONTEND_DIR" >/dev/null
if [ ! -d node_modules ]; then
  npm ci
fi
npm run build
popd >/dev/null

echo "==> 2/3 Building relocatable Python 3.13 runtime (with en_core_web_md + permissive dicts)..."
if command -v uv >/dev/null 2>&1; then
  uv run --no-project --python 3.13 python "$SCRIPT_DIR/build_python_runtime.py"
else
  REPO_PYTHON="$TRANSLATE_ROOT/../.venv/bin/python"
  if [ ! -x "$REPO_PYTHON" ]; then
    REPO_PYTHON="python3"
  fi
  "$REPO_PYTHON" "$SCRIPT_DIR/build_python_runtime.py"
fi

echo "==> 3/3 Generating icons and building StrangeLang Translate Tauri bundles ($BUNDLES)..."
pushd "$DESKTOP_DIR" >/dev/null
if [ ! -d node_modules ]; then
  npm ci
fi
npx tauri icon src-tauri/icons/app-icon.png
npx tauri build --bundles "$BUNDLES"
popd >/dev/null

echo "Build complete! Installers under: $DESKTOP_DIR/src-tauri/target/release/bundle/"
