@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
    echo Please run start_web.bat once to install the project first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m econ_agent.agent.ima
pause
