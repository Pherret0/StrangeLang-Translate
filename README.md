# StrangeLang Translate (`strangelang-translate`)

Standalone, read-only translation app and runtime for compiled `.slang` language packs, licensed under the **BSD 3-Clause Licence**.

It supports:
- Bidirectional **English ↔ Conlang** and **Conlang ↔ Conlang** translation of prose and `.txt` files.
- **Native Desktop Application** (Windows `.exe`, macOS `.dmg`, Linux `.AppImage`/`.deb` via Tauri v2) with `.slang` OS file associations, native Open File dialogues, one-click optional heavy parser model downloads (`en_core_web_trf` with ONNX DirectML/CPU or NVIDIA CUDA acceleration, `en_core_web_lg`, `en_core_web_sm`), and a built-in Offline Kaikki Dictionary SQLite manager.
- Optional **IPA pronunciation** display alongside translated text.
- Instant translation with clickable **Review Ambiguities** drawer (including Proper Noun re-tagging) and optional **Ask Before Translating** mode.
- Both admin-mounted server packs (`/packs`) and **ephemeral session-local `.slang` uploads** stored strictly in server RAM with configurable idle TTL (and transparent browser IndexedDB re-attachment).
- Runtime enforcement of each `.slang` pack's own `dataset_licence_policy` (`permissive_only` vs `allow_sharealike`), optional mounted full-English Wiktionary/Kaikki SQLite index (`KAIKKI_OFFLINE_DB`), and 3-tier rate limiting (`session` → `ip` → `global`) with JSON stdout telemetry and automatic local CMUdict fallback.

---

## Standalone Desktop Application

Pre-built native installers for Windows, macOS, and Linux are published from tagged releases (`v*`) on GitHub Releases under the **BSD 3-Clause Licence**.

### Key Desktop Capabilities
- **Local `.slang` File Integration:** Double-click any `.slang` file to open it directly in StrangeLang Translate (additional files forward cleanly to the already-running single window).
- **Offline-First Bundled Runtime:** Ships with a relocatable Python 3.13 + `uv` runtime, `en_core_web_md` (*Fast & Balanced*), and pre-baked permissive dictionaries (Britfone, CMUdict, WordNet 3.0) copied into your local user data directory on first launch:
  - Windows: `%LOCALAPPDATA%\StrangeLang\`
  - macOS: `~/Library/Application Support/StrangeLang/`
  - Linux: `~/.local/share/StrangeLang/` (or `$XDG_DATA_HOME/StrangeLang/`)
- **On-Demand Heavy Parsers:** Open **Parser** in the top bar to install *Best Accuracy* (`en_core_web_trf`), *Large Vocabulary* (`en_core_web_lg`), or *Lightweight* (`en_core_web_sm`) into the shared user overlay (`parser_overlay/py313` inside the user data directory above). On NVIDIA GPU systems, an optional **Use NVIDIA CUDA acceleration** checkbox installs `onnxruntime-gpu` + CUDA 12 runtime wheels; otherwise DirectML (Windows) / ONNX CPU is used.
- **Offline Kaikki SQLite Manager:** Click **Offline Dictionary** in the top bar to mount an existing `kaikki_en.sqlite` database or build one locally from a `.jsonl` / `.jsonl.gz` dump with live progress.

### Privacy & Network Behaviour
- **Zero telemetry or analytics:** StrangeLang Translate sends no usage tracking, crash dumps, or user prose anywhere. All translation runs locally on `127.0.0.1` inside the embedded desktop server.
- **Web-hosted vs Local Desktop isolation:** Public web deployments (`local_desktop_mode=false`) leave `/api/local/*` and `/api/update-check` completely disabled (`404`) and keep parser configuration read-only.
- **Outbound requests:** Outbound HTTPS requests occur only when:
  1. You translate uncached words in an `allow_sharealike` pack without a mounted `kaikki_en.sqlite` (`kaikki.org`),
  2. You click **Install Model** in the Parser modal (`github.com/explosion/spacy-models`, `download.pytorch.org`, `pypi.org`), or
  3. The opt-out release check queries GitHub Releases (`api.github.com/repos/Pherret0/StrangeLang-Translate/releases/latest`, toggleable permanently via **"Don't check for updates"**).

### Building the Desktop Installer from Source

Common prerequisites across all operating systems:
- **Node.js 22+**, **Python 3.13+**, **`uv`**, and **Rust** (`rustup` stable toolchain).

OS-specific prerequisites:
- **Windows:** Visual Studio 2022 Build Tools (`Microsoft.VisualStudio.Workload.VCTools` + Windows SDK).
- **macOS:** Xcode Command Line Tools (`xcode-select --install`).
- **Linux (Debian / Ubuntu):**
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev patchelf
  ```

**Build on Windows (PowerShell):**
```powershell
# From translate/
.\scripts\build_desktop.ps1
```
Output NSIS installer: `translate/desktop/src-tauri/target/release/bundle/nsis/`.

**Build on macOS / Linux (Bash / Zsh):**
```bash
# From translate/
chmod +x scripts/build_desktop.sh
./scripts/build_desktop.sh
```
Output bundles:
- **macOS:** `translate/desktop/src-tauri/target/release/bundle/dmg/`
- **Linux:** `translate/desktop/src-tauri/target/release/bundle/deb/` and `.../bundle/appimage/`

### Verifying Release Checksums & GPG Signatures
Each GitHub Release includes `SHA256SUMS.txt` and a detached signature `SHA256SUMS.txt.asc`, verified in CI against [`KEYS.asc`](./KEYS.asc) at the repository root:

- **UID:** `Ellie Strange <elliestrange2201@gmail.com>`
- **Fingerprint:** `DD64 6A52 2863 B6AE EF73 33A5 6B83 349D 1434 C307`

```bash
# macOS / Linux (Bash / Zsh)
gpg --import KEYS.asc
gpg --verify SHA256SUMS.txt.asc SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

```powershell
# Windows (PowerShell)
gpg --import .\KEYS.asc
gpg --verify .\SHA256SUMS.txt.asc .\SHA256SUMS.txt
Get-FileHash ".\StrangeLang Translate_0.1.0_x64-setup.exe" -Algorithm SHA256
```

### Code Signing Policy
- Free code signing for Windows desktop releases is being arranged through [SignPath.io](https://about.signpath.io/), with certificates provided by the [SignPath Foundation](https://signpath.org/).
- Signed binaries are built exclusively from this public repository via automated GitHub Actions workflows (`.github/workflows/release-desktop.yml`).
- **Committers / Approvers:** Ellie Strange (`@Pherret0`, project author and sole maintainer).
- **Privacy Policy:** See **Privacy & Network Behaviour** above (zero telemetry; local-only execution).

---

## Container Deployment

```bash
cd translate
mkdir -p packs   # Optional: drop .slang files here to serve them by default
docker compose up --build -d
```

Open `http://localhost:8000`. If `./packs` is empty and `ALLOW_PACK_UPLOAD=true`, visitors see a clean dropzone to load their own `.slang` pack privately into their browser session.

---

## Optional Full Offline Kaikki / Wiktionary Index

For public hosts that want 100% offline English coverage for `allow_sharealike` packs—without waiting on `kaikki.org` network round-trips or consuming live rate-limit quotas—you can pre-build a compact, read-only SQLite index (`kaikki_en.sqlite`).

### How It Works
- `build-kaikki-index` streams either the raw Wiktextract dump or a legacy English Kaikki dump line by line in constant memory, filters automatically to single-word English entries (`lang_code == "en"`), skips redirects and other languages, and extracts **only**:
  - IPA transcriptions (preferring Received Pronunciation / UK tags),
  - Universal POS tags, and
  - `form_of`, `alt_of`, and synchronic morpheme links (used for mis-lemmatised forms and compound words).
- While scanning, it prints periodic progress every 100,000 lines by default (`--progress-every`).
- The compacted database is typically **~30–80 MB** and indexed by word. At runtime, `allow_sharealike` packs check `kaikki_en.sqlite` in microseconds before attempting any outbound HTTPS lookup (and never spend rate-limiter tokens on indexed words).
- Packs compiled with `dataset_licence_policy: "permissive_only"` automatically ignore `KAIKKI_OFFLINE_DB` and stick strictly to bundled permissive dictionaries (Britfone MIT, CMUdict, WordNet 3.0).

### Step 1 — Download the Dump
**Primary (long-term, non-deprecated):** Download `raw-wiktextract-data.jsonl.gz` (~2.9 GB compressed) from Kaikki's raw data page:
- [https://kaikki.org/dictionary/rawdata.html](https://kaikki.org/dictionary/rawdata.html)
- **Do not decompress it** — pass `raw-wiktextract-data.jsonl.gz` directly into `build-kaikki-index`. It streams `.jsonl.gz` directly in constant RAM and filters out non-English and redirect lines on the fly.
- *(Why not `kaikki.org-dictionary-English.jsonl`?)* The per-language postprocessed bulk links at the bottom of `https://kaikki.org/dictionary/English/` are marked deprecated by Kaikki and slated for removal; if they are still present when you run this, they also work with `build-kaikki-index` and scan faster, though `raw-wiktextract-data.jsonl.gz` is the maintained upstream archive.
- **Permanent upstream fallback (independent of `kaikki.org`):** If Kaikki dumps are ever unavailable, you can generate the exact same raw JSONL format yourself from Wikimedia's official English Wiktionary XML dump ([dumps.wikimedia.org/enwiktionary/](https://dumps.wikimedia.org/enwiktionary/)) using the open-source [`wiktextract`](https://github.com/tatuylonen/wiktextract) CLI (`wiktwords`).

Place the downloaded file inside `translate/data/` (for example `translate/data/raw-wiktextract-data.jsonl.gz`).

### Step 2 — Compact It into `kaikki_en.sqlite`
The builder writes atomically to a `.tmp` file first and swaps it into place on completion, so interrupted builds never leave a half-written database.

**Option A — Using your local `.venv` or installed CLI:**
```powershell
# Windows PowerShell (from translate/)
..\.venv\Scripts\strangelang-translate.exe build-kaikki-index `
  --input .\data\raw-wiktextract-data.jsonl.gz `
  --output .\data\kaikki_en.sqlite
```
```bash
# Linux / macOS
strangelang-translate build-kaikki-index \
  --input ./data/raw-wiktextract-data.jsonl.gz \
  --output ./data/kaikki_en.sqlite
```

**Option B — Directly via Docker (handy on a VPS with no local Python environment):**
```bash
cd translate
mkdir -p data
docker compose run --rm --user "$(id -u):$(id -g)" \
  -v ./data:/data \
  strangelang-translate \
  strangelang-translate build-kaikki-index \
  --input /data/raw-wiktextract-data.jsonl.gz \
  --output /data/kaikki_en.sqlite
```

Once `data/kaikki_en.sqlite` is built, you can delete `raw-wiktextract-data.jsonl.gz` to reclaim disc space.

### Step 3 — Mount & Enable in Runtime Configuration
**Docker Compose (`translate/docker-compose.yml`):**
Uncomment these two lines in [`docker-compose.yml`](./docker-compose.yml):
1. Under `environment:`:
   ```yaml
   KAIKKI_OFFLINE_DB: /data/kaikki_en.sqlite
   ```
2. Under `volumes:`:
   ```yaml
   - ./data/kaikki_en.sqlite:/data/kaikki_en.sqlite:ro
   ```
*(Recommended for zero external Kaikki dependence)* Set `ENABLE_LIVE_KAIKKI: "false"` in `docker-compose.yml` once `kaikki_en.sqlite` is mounted. This removes all runtime reliance on Kaikki's per-word `/dictionary/English/meaning/.../*.jsonl` files as well. Then start or recreate the container:
```bash
docker compose up -d
```

**Local Python CLI (`serve`):**
```bash
strangelang-translate serve --host 127.0.0.1 --port 8000 --packs-dir ./packs --kaikki-offline-db ./data/kaikki_en.sqlite
```

### Step 4 — Verify, Monitor Staleness & Refresh
- Query `GET http://localhost:8000/api/config` (or `curl http://localhost:8000/api/config`) and confirm `"kaikki_offline_mounted": true`.
- **Automatic Stale-Snapshot Detection**: Whenever a word misses the mounted `kaikki_en.sqlite` index and resolves via live `kaikki.org`, the Web Translator logs a single-line JSON event (`"event": "kaikki_offline_stale_miss"`) to stdout and flags `"kaikki_offline.update_recommended": true` (with sample missed words) in `GET /api/metrics`. Genuine 404 misses do not trigger this alert.
- To refresh Wiktionary coverage later, build a new index under a temporary path (e.g. `data/kaikki_en_new.sqlite`), replace `data/kaikki_en.sqlite`, and restart the container (`docker compose restart`).

> **Note for Studio CLI users**: `strangelang translate` automatically detects `kaikki_en.sqlite` from `$KAIKKI_OFFLINE_DB`, `~/.strangelang/cache/kaikki_en.sqlite`, or `translate/data/kaikki_en.sqlite` for `allow_sharealike` projects/packs (override with `--kaikki-offline-db <path>` or bypass with `--no-kaikki-offline`), and notifies you if any words missed your local index and fell back to live `kaikki.org`.

### Licensing & Git Hygiene
`kaikki_en.sqlite` is derived from English Wiktionary / Kaikki (**CC BY-SA 4.0** ShareAlike data). Keep it strictly as an external read-only host volume mounted at runtime—never bake it into the BSD-3-Clause container image (`Dockerfile`) and never commit `.jsonl`, `.jsonl.gz`, or `.sqlite` files into Git (`translate/.gitignore` ignores `data/`, `*.sqlite`, `*.jsonl`, and `*.jsonl.gz` by default).

---

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `STRANGELANG_PACKS_DIR` | `/packs` | Directory of read-only `.slang` files served to all visitors |
| `ALLOW_PACK_UPLOAD` | `true` | Allow visitor-uploaded `.slang` packs held in RAM only |
| `PACK_IDLE_TTL_SECONDS` | `1800` | Seconds before idle uploaded packs are evicted from RAM |
| `MAX_UPLOADED_PACKS` | `32` | Maximum concurrent uploaded packs in RAM (LRU eviction) |
| `MAX_PACK_UPLOAD_MB` | `25` | Max compressed `.slang` upload size (MB) |
| `MAX_PACK_UNCOMPRESSED_MB` | `100` | Zip-bomb decompressed cap (MB) |
| `MAX_TEXT_CHARS` | `50000` | Max source characters per request |
| `MAX_FILE_UPLOAD_MB` | `2` | Max `.txt` upload size (MB) |
| `MAX_CONCURRENT_TRANSLATIONS` | `4` | Max concurrent server translation workers |
| `ENABLE_LIVE_KAIKKI` | `true` | Enable live `kaikki.org` fallback for uncached `allow_sharealike` words |
| `KAIKKI_OFFLINE_DB` | *(unset)* | Optional path to compacted `kaikki_en.sqlite` |
| `STRANGELANG_CACHE_DIR` | `/var/cache/strangelang` | Shared persistent cache directory |
| `KAIKKI_SESSION_RATE_LIMIT` | `30` | Layer 1 per-session uncached live Kaikki calls / 60s |
| `KAIKKI_IP_RATE_LIMIT` | `200` | Layer 2 per-IP backstop / 60s (VPN/NAT safe) |
| `KAIKKI_GLOBAL_RPS` | `5.0` | Layer 3 global outbound Kaikki requests/second cap |
| `ADMIN_METRICS_TOKEN` | *(unset)* | Enables Bearer-authenticated `GET /api/metrics` when set |
| `TRUST_PROXY_HEADERS` | `false` | Honour `X-Forwarded-For` behind nginx/Caddy/Cloudflare |

---

## Local Development

```bash
# 1. Build frontend bundle
cd translate/frontend
npm install
npm run build

# 2. Run API + SPA locally
cd ..
strangelang-translate serve --host 127.0.0.1 --port 8000 --packs-dir ./packs
```
