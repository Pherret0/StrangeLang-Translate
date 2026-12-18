$ErrorActionPreference = "Stop"

$TranslatorRoot = Split-Path -Parent $PSScriptRoot
$FrontendDir = Join-Path $TranslatorRoot "frontend"
$DesktopDir = Join-Path $TranslatorRoot "desktop"

# Ensure Rust/Cargo and uv installed via winget are visible in PATH
$ExtraPaths = @(
    (Join-Path $env:USERPROFILE ".cargo\bin"),
    (Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links")
)
foreach ($p in $ExtraPaths) {
    if ((Test-Path $p) -and ($env:Path -notlike "*$p*")) {
        $env:Path = "$p;$env:Path"
    }
}

Write-Host "==> 1/3 Building Translator frontend..."
Push-Location $FrontendDir
try {
    if (-not (Test-Path "node_modules")) { npm.cmd ci }
    npm.cmd run build
} finally {
    Pop-Location
}

Write-Host "==> 2/3 Building relocatable Python runtime (with en_core_web_md + permissive dicts)..."
$PythonExe = Join-Path (Split-Path -Parent $TranslatorRoot) ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) { $PythonExe = "python" }
& $PythonExe (Join-Path $PSScriptRoot "build_python_runtime.py")
if ($LASTEXITCODE -ne 0) { throw "Python runtime build failed ($LASTEXITCODE)." }

Write-Host "==> 3/3 Generating icons and building StrangeLang Translator Tauri Windows NSIS installer..."
Push-Location $DesktopDir
try {
    if (-not (Test-Path "node_modules")) { npm.cmd ci }
    npx.cmd tauri icon src-tauri/icons/app-icon.png
    if ($LASTEXITCODE -ne 0) { throw "Tauri icon generation failed ($LASTEXITCODE)." }
    npx.cmd tauri build --bundles nsis
    if ($LASTEXITCODE -ne 0) { throw "Tauri build failed ($LASTEXITCODE)." }
} finally {
    Pop-Location
}

Write-Host "Build complete! Installers under: $DesktopDir\src-tauri\target\release\bundle\nsis"
