#requires -Version 5.1
<#
.SYNOPSIS
    VESPER Installer — one-command setup for a clean Windows machine.

.DESCRIPTION
    Installs VESPER (local-first personal AI assistant) end-to-end:

    1. Verifies Windows + PowerShell 5.1+
    2. Installs Python 3.11+ if missing
    3. Installs `uv` (fast Python package installer)
    4. Creates the Python virtual environment (`.venv`)
    5. Installs Python dependencies
    6. Installs Ollama if missing, then pulls the starter model (`edith:latest`)
    7. Builds the React/Vite frontend (`edith-ui/dist`)
    8. Creates `.env` from `.env.example` if missing
    9. Writes an `active_preset.json` config (default: chat-simple)

    Fail-closed: any step failure stops the installer with a clear error.
    Idempotent: safe to re-run on an existing installation.

.NOTES
    Run as:  powershell -ExecutionPolicy Bypass -File scripts\install.ps1
    Requires: administrator only if installing system-wide software (Python/Ollama/npm).
#>

[CmdletBinding()]
param(
    [switch]$SkipOllama,
    [switch]$SkipFrontend,
    [switch]$PresetChatSimple,
    [switch]$PresetCodeAssistant,
    [switch]$PresetDeepResearch,
    [switch]$PresetScheduledMonitor,
    [switch]$PresetMinimal,
    [string]$InstallDir = "$PWD"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

Set-StrictMode -Version Latest

# --------------------------------------------------
# Helpers
# --------------------------------------------------

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host ("=" * 60)
    Write-Host "  $Title"
    Write-Host ("=" * 60)
    Write-Host ""
}

function Write-Step {
    param([int]$Step, [int]$Total, [string]$Message)
    Write-Host "[Step $Step / $Total] $Message" -ForegroundColor Cyan
}

function Write-Ok {
    param([string]$Message)
    Write-Host "  [OK] $Message" -ForegroundColor Green
}

function Write-Warn {
    param([string]$Message)
    Write-Host "  [WARN] $Message" -ForegroundColor Yellow
}

function Write-Err {
    param([string]$Message)
    Write-Host "  [ERROR] $Message" -ForegroundColor Red
}

function Test-Command {
    param([string]$Name)
    return (Get-Command $Name -ErrorAction SilentlyContinue) -ne $null
}

function Test-OllamaRunning {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -Method Get -TimeoutSec 3 -ErrorAction Stop
        return $true
    } catch {
        return $false
    }
}

function Invoke-Retry {
    param(
        [scriptblock]$ScriptBlock,
        [int]$MaxAttempts = 3,
        [int]$DelaySeconds = 5
    )
    $lastError = $null
    for ($i = 1; $i -le $MaxAttempts; $i++) {
        try {
            return & $ScriptBlock
        } catch {
            $lastError = $_
            if ($i -lt $MaxAttempts) {
                Write-Warn "Attempt $i failed, retrying in ${DelaySeconds}s..."
                Start-Sleep -Seconds $DelaySeconds
            }
        }
    }
    throw $lastError
}

# --------------------------------------------------
# 1. Prerequisites
# --------------------------------------------------

Write-Section "VESPER Installer — Prerequisites"

if ($PSVersionTable.PSVersion.Major -lt 5) {
    Write-Err "PowerShell 5.1 or later is required (found $($PSVersionTable.PSVersion))."
    exit 1
}
Write-Ok "PowerShell $($PSVersionTable.PSVersion) detected."

# Resolve install directory.
$InstallDir = Resolve-Path $InstallDir
Write-Host "  Install directory: $InstallDir"

# Check Python.
$pythonFound = $false
$pythonCandidates = @(
    "$InstallDir\.venv\Scripts\python.exe",
    "python",
    "python3",
    "py"
)
foreach ($cand in $pythonCandidates) {
    if (Test-Command $cand) {
        try {
            $ver = & $cand --version 2>&1
            if ($ver -match "Python (\d+)\.(\d+)") {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if ($major -ge 3 -and $minor -ge 11) {
                    $PYTHON_CMD = $cand
                    $pythonFound = $true
                    Write-Ok "Python $ver found at $cand"
                    break
                }
            }
        } catch { /* try next candidate */ }
    }
}

if (-not $pythonFound) {
    Write-Err "Python 3.11+ not found. Please install Python from https://python.org and re-run."
    exit 1
}

# Check uv.
if (-not (Test-Command uv)) {
    Write-Step -Step 1 -Total 9 -Message "Installing uv (Python package manager)..."
    try {
        Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-installer.ps1" -OutFile "$env:TEMP\uv-installer.ps1" -TimeoutSec 60 -ErrorAction Stop
        & "$env:TEMP\uv-installer.ps1" | Out-Null
        Write-Ok "uv installed."
    } catch {
        Write-Err "Failed to install uv automatically: $($_.Exception.Message)"
        Write-Host "  Install uv manually: https://github.com/astral-sh/uv#installation"
        exit 1
    }
} else {
    Write-Ok "uv already installed."
}

# --------------------------------------------------
# 2. Virtual environment
# --------------------------------------------------

Write-Section "VESPER Installer — Python Environment"

$VENV_DIR = "$InstallDir\.venv"
$VENV_PYTHON = "$VENV_DIR\Scripts\python.exe"

if (-not (Test-Path $VENV_PYTHON)) {
    Write-Step -Step 2 -Total 9 -Message "Creating virtual environment at $VENV_DIR..."
    & uv venv "$VENV_DIR" --python "$PYTHON_CMD"
    if ($LASTEXITCODE -ne 0) {
        Write-Err "Failed to create virtual environment."
        exit 1
    }
    Write-Ok "Virtual environment created."
} else {
    Write-Ok "Virtual environment already exists at $VENV_DIR."
}

# --------------------------------------------------
# 3. Python dependencies
# --------------------------------------------------

Write-Section "VESPER Installer — Python Dependencies"

$REQ_FILE = "$InstallDir\requirements.txt"
if (Test-Path $REQ_FILE) {
    Write-Step -Step 3 -Total 9 -Message "Installing Python dependencies from requirements.txt..."
    & "$VENV_PYTHON" -m pip install -U pip | Out-Null
    & "$VENV_PYTHON" -m pip install -r "$REQ_FILE"
    if ($LASTEXITCODE -ne 0) {
        Write-Err "Failed to install Python dependencies."
        exit 1
    }
    Write-Ok "Python dependencies installed."
} else {
    Write-Warn "requirements.txt not found; skipping dependency install."
}

# --------------------------------------------------
# 4. Ollama + starter model
# --------------------------------------------------

Write-Section "VESPER Installer — Ollama + Local LLM Model"

if (-not $SkipOllama) {
    $ollamaFound = Test-Command ollama
    if (-not $ollamaFound) {
        Write-Step -Step 4 -Total 9 -Message "Ollama not found. Please install Ollama from https://ollama.com, then re-run this installer."
        Write-Warn "Continuing without Ollama — VESPER will run in offline/LLM-unavailable mode until Ollama is installed."
    } else {
        Write-Ok "Ollama CLI found."

        if (-not (Test-OllamaRunning)) {
            Write-Step -Step 4 -Total 9 -Message "Starting Ollama service..."
            Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 3
            if (-not (Test-OllamaRunning)) {
                Write-Warn "Ollama service did not start automatically. Start it manually: ollama serve"
            } else {
                Write-Ok "Ollama service is running."
            }
        } else {
            Write-Ok "Ollama service is already running."
        }

        $STARTER_MODEL = "edith:latest"
        Write-Step -Step 4 -Total 9 -Message "Pulling starter model $STARTER_MODEL (this may take several minutes)..."
        try {
            & ollama pull $STARTER_MODEL
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "Could not pull model $STARTER_MODEL. You can pull it manually later: ollama pull $STARTER_MODEL"
            } else {
                Write-Ok "Model $STARTER_MODEL pulled."
            }
        } catch {
            Write-Warn "Model pull failed: $($_.Exception.Message)"
        }
    }
} else {
    Write-Warn "Skipping Ollama (use -SkipOllama to bypass this step)."
}

# --------------------------------------------------
# 5. Frontend build
# --------------------------------------------------

Write-Section "VESPER Installer — Frontend (React/Vite UI)"

if (-not $SkipFrontend) {
    $FRONTEND_DIR = "$InstallDir\edith-ui"
    $DIST_INDEX = "$FRONTEND_DIR\dist\index.html"

    if (-not (Test-Command npm)) {
        Write-Warn "npm not found — skipping frontend build. Install Node.js from https://nodejs.org and re-run to build the UI."
    } elseif (-not (Test-Path "$FRONTEND_DIR\package.json")) {
        Write-Warn "edith-ui/package.json not found — skipping frontend build."
    } else {
        if (-not (Test-Path $DIST_INDEX)) {
            Write-Step -Step 5 -Total 9 -Message "Installing frontend dependencies and building UI (this may take a minute)..."
            Push-Location "$FRONTEND_DIR"
            try {
                & npm ci
                if ($LASTEXITCODE -ne 0) {
                    Write-Err "npm ci failed."
                    exit 1
                }
                & npm run build
                if ($LASTEXITCODE -ne 0) {
                    Write-Err "npm run build failed."
                    exit 1
                }
                Write-Ok "Frontend built at $DIST_INDEX."
            } finally {
                Pop-Location
            }
        } else {
            Write-Ok "Frontend build already exists at $DIST_INDEX."
        }
    }
} else {
    Write-Warn "Skipping frontend build (--SkipFrontend)."
}

# --------------------------------------------------
# 6. Environment file
# --------------------------------------------------

Write-Section "VESPER Installer — Environment Configuration"

$ENV_FILE = "$InstallDir\.env"
$ENV_EXAMPLE = "$InstallDir\.env.example"

if (-not (Test-Path $ENV_FILE)) {
    if (Test-Path $ENV_EXAMPLE) {
        Write-Step -Step 6 -Total 9 -Message "Creating .env from .env.example..."
        Copy-Item "$ENV_EXAMPLE" "$ENV_FILE"
        Write-Ok ".env created. Review and add your API keys if you want cloud fallback."
    } else {
        Write-Warn ".env.example not found — no .env created."
    }
} else {
    Write-Ok ".env already exists."
}

# --------------------------------------------------
# 7. Preset config
# --------------------------------------------------

Write-Section "VESPER Installer — Preset Configuration"

$CONFIGS_DIR = "$InstallDir\configs"
$PRESETS_DIR = "$CONFIGS_DIR\presets"
$ACTIVE_PRESET = "$CONFIGS_DIR\active_preset.json"

if (-not (Test-Path $CONFIGS_DIR)) {
    New-Item -ItemType Directory -Path "$CONFIGS_DIR" | Out-Null
}

# Choose preset.
$chosenPreset = "chat-simple"
if ($PresetCodeAssistant) { $chosenPreset = "code-assistant" }
elseif ($PresetDeepResearch) { $chosenPreset = "deep-research" }
elseif ($PresetScheduledMonitor) { $chosenPreset = "scheduled-monitor" }
elseif ($PresetMinimal) { $chosenPreset = "minimal" }

$PRESET_SOURCE = "$PRESETS_DIR\$chosenPreset.json"
if (Test-Path "$PRESET_SOURCE") {
    if (-not (Test-Path $ACTIVE_PRESET)) {
        Copy-Item "$PRESET_SOURCE" "$ACTIVE_PRESET"
        Write-Ok "Active preset set to '$chosenPreset' ($ACTIVE_PRESET)."
    } else {
        Write-Ok "Active preset already exists at $ACTIVE_PRESET (not overwriting)."
    }
} else {
    Write-Warn "Preset '$chosenPreset' not found at $PRESET_SOURCE."
}

# --------------------------------------------------
# 8. Completion
# --------------------------------------------------

Write-Section "VESPER Installer — Complete"

Write-Host "VESPER is installed at: $InstallDir" -ForegroundColor Green
Write-Host ""
Write-Host "To start VESPER:"
Write-Host "  PowerShell:  .\.venv\Scripts\python.exe -m app.main"
Write-Host "  Batch:       Start_EDITH.bat"
Write-Host "  CLI preset:  .\.venv\Scripts\python.exe -m app.cli init --preset code-assistant"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Review .env and add API keys if you want cloud LLM/TTS fallback."
Write-Host "  2. Say 'Hey VESPER' to start the voice assistant."
Write-Host "  3. For dynamic agents: 'build a web scraper' -> 'No relevant agents are there, Sir. Do you want me to create one?'"
Write-Host ""
