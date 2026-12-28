@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

rem Auto-detect Windows system proxy when HTTP_PROXY is not already set
set "_SYS_PROXY="
if not defined HTTP_PROXY (
    for /f "tokens=3" %%e in ('reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings" /v ProxyEnable 2^>nul ^| findstr /i "ProxyEnable"') do (
        if /i "%%e"=="0x1" (
            for /f "tokens=3" %%s in ('reg query "HKCU\Software\Microsoft\Windows\CurrentVersion\Internet Settings" /v ProxyServer 2^>nul ^| findstr /i "ProxyServer"') do (
                set "_SYS_PROXY=%%s"
            )
        )
    )
)
if defined _SYS_PROXY if /i not "%_SYS_PROXY:~0,7%"=="http://" if /i not "%_SYS_PROXY:~0,8%"=="https://" set "_SYS_PROXY=http://%_SYS_PROXY%"
if defined _SYS_PROXY (
    set "HTTP_PROXY=%_SYS_PROXY%"
    set "HTTPS_PROXY=%_SYS_PROXY%"
    set "NODE_USE_ENV_PROXY=1"
    set "NO_PROXY=localhost,127.0.0.1"
    set "_SYS_PROXY="
)

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :verify_venv
goto :create_venv

:verify_venv
if defined ECON_AGENT_DRY_RUN goto :check_deps
"%VENV_PY%" -c "import sys" >nul 2>&1
if not errorlevel 1 goto :check_deps
echo [INFO] Detected .venv from another computer or path; rebuilding local .venv ...
rmdir /s /q ".venv" >nul 2>&1

:create_venv

echo [1/3] Creating local Python virtual environment .venv ...
set "SYS_PY="
where py >nul 2>&1
if errorlevel 1 goto :try_python

py -3.12 --version >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.12"
if defined SYS_PY goto :have_sys_py

py -3.13 --version >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.13"
if defined SYS_PY goto :have_sys_py

py -3.11 --version >nul 2>&1
if not errorlevel 1 set "SYS_PY=py -3.11"
if defined SYS_PY goto :have_sys_py

:try_python
where python >nul 2>&1
if not errorlevel 1 set "SYS_PY=python"

:have_sys_py
if not defined SYS_PY (
    echo [ERROR] Python 3.11+ was not found. Please install Python 3.12 or 3.13 and retry.
    if not defined ECON_AGENT_NO_PAUSE pause
    exit /b 1
)

if defined ECON_AGENT_DRY_RUN (
    echo [DRY_RUN] VENV_CMD=%SYS_PY% -m venv .venv
    exit /b 0
)

echo Running: %SYS_PY% -m venv .venv
%SYS_PY% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv.
    if not defined ECON_AGENT_NO_PAUSE pause
    exit /b 1
)

:check_deps
if defined ECON_AGENT_DRY_RUN (
    echo [DRY_RUN] SERVE_CMD="%VENV_PY%" -m econ_agent serve --host 127.0.0.1 --port 8765
    exit /b 0
)

"%VENV_PY%" -c "import pydantic_monty, pypdf, econ_agent, starlette, uvicorn, httpx, statsmodels, pyarrow, langchain, langgraph.checkpoint.sqlite.aio" >nul 2>&1
if not errorlevel 1 goto :launch

echo [2/3] Installing dependencies ^(first run only, please wait^)...
"%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
"%VENV_PY%" -m pip install -r requirements.txt -e .
if not errorlevel 1 goto :launch

echo Default PyPI failed, retrying with Tsinghua mirror ...
"%VENV_PY%" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt -e .
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    if not defined ECON_AGENT_NO_PAUSE pause
    exit /b 1
)

:launch
if not defined ECON_OPENBB goto :serve
echo Checking OpenBB and daily price providers ...
"%VENV_PY%" -c "from importlib.metadata import version; assert [version(p) for p in ('openbb','openbb-equity','openbb-index','openbb-yfinance')]==['5.0.0','2.0.0','2.0.0','2.1.0']; import akshare,yfinance" >nul 2>&1
if not errorlevel 1 goto :check_obb
"%VENV_PY%" -m pip install -r requirements.txt -r requirements-live.txt
if errorlevel 1 goto :live_fail
:check_obb
"%VENV_PY%" -c "from openbb import obb; assert callable(obb.equity.price.historical) and callable(obb.index.price.historical)"
if not errorlevel 1 goto :serve
:live_fail
echo [ERROR] OpenBB setup failed. Check network, Python version and messages above.
if not defined ECON_AGENT_NO_PAUSE pause
exit /b 1
:serve
echo [3/3] Starting Econometric Agent Web Chat UI on http://127.0.0.1:8765 ...
set "ECON_AUTO_BROWSER=1"
"%VENV_PY%" -m econ_agent serve --host 127.0.0.1 --port 8765
if not defined ECON_AGENT_NO_PAUSE pause
