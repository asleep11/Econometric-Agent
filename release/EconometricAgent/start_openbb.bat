@echo off
setlocal
set "ECON_OPENBB=1"
call "%~dp0start_web.bat"
exit /b %errorlevel%
