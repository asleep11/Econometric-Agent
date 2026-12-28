@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Please run start_web.bat once, stop the server, then retry.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m pip install "akshare>=1.20.80" 
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -c "import akshare,pandas;print('AKShare',akshare.__version__)"
if errorlevel 1 goto :failed
echo Ready. Restart your original start_web.bat and refresh with Ctrl+F5.
pause
exit /b 0
:failed
echo Installation failed. Check pip and network settings.
pause
exit /b 1
