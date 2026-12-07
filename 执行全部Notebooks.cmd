@echo off
setlocal
cd /d "%~dp0"
"%~dp0datas\runtime\python\python.exe" "%~dp0codes\execute_notebooks.py"
pause
