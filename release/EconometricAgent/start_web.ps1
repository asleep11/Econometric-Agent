Set-Location $PSScriptRoot
$venvPy = ".\.venv\Scripts\python.exe"

if (Test-Path $venvPy) {
    & $venvPy -c "import sys" 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[INFO] Detected .venv from another computer or path; rebuilding local .venv ..." -ForegroundColor Yellow
        Remove-Item -Recurse -Force ".venv" -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $venvPy)) {
    Write-Host "[1/3] Creating local Python virtual environment .venv ..." -ForegroundColor Yellow
    $sysPy = $null
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in @("-3.12", "-3.13", "-3.11")) {
            & py $v --version 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { $sysPy = @("py", $v); break }
        }
    }
    if (-not $sysPy -and (Get-Command python -ErrorAction SilentlyContinue)) {
        $sysPy = @("python")
    }
    if (-not $sysPy) {
        throw "Python 3.11+ not found. Please install Python 3.12 or 3.13 first."
    }
    if ($sysPy.Count -eq 2) {
        & $sysPy[0] $sysPy[1] -m venv .venv
    } else {
        & $sysPy[0] -m venv .venv
    }
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
}

& $venvPy -c "import pypdf, econ_agent, starlette, uvicorn, httpx, statsmodels, pyarrow, langchain, langgraph.checkpoint.sqlite.aio" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[2/3] Installing dependencies (first run only)..." -ForegroundColor Yellow
    & $venvPy -m pip install -r requirements.txt -e .
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Default PyPI failed, retrying with Tsinghua mirror..." -ForegroundColor Yellow
        & $venvPy -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt -e .
        if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    }
}

Write-Host "[3/3] Starting Econometric Agent Web Chat UI on http://127.0.0.1:8765 ..." -ForegroundColor Cyan
Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://127.0.0.1:8765" } | Out-Null
& $venvPy -m econ_agent serve --host 127.0.0.1 --port 8765
