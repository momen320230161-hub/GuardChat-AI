param([ValidatePattern('^(smoke|development|full)(-modern)?-[0-9]+$')][string]$Run='full-42', [string]$ModelRoot=$env:GUARDCHAT_MODEL_ROOT)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$env:GUARDCHAT_RUN = $Run
if ($ModelRoot) { $env:GUARDCHAT_MODEL_ROOT = $ModelRoot }
if (!(Test-Path 'frontend/dist/index.html')) {
    Push-Location frontend
    try {
        npm ci --no-audit --no-fund
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        npm run build
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
    } finally { Pop-Location }
}
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --no-access-log
