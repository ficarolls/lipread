@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" "%~dp0lipread.py" %*
set "result=%errorlevel%"
pause
exit /b %result%
