@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PYTHONPATH=%SCRIPT_DIR%src"
echo Starting LexiVision Studio on http://127.0.0.1:8765 ...
python -m lexivision.cli serve --host 127.0.0.1 --port 8765
pause
