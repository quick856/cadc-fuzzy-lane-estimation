@echo off
setlocal
cd /d "%~dp0"
"%~dp0datas\runtime\python\python.exe" "%~dp0codes\run.py" all %*
if errorlevel 1 (echo Failed. Please read the error above.) else (echo Completed. Open the local HTML result viewer.)
pause
