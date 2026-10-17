@echo off
rem Double-click to start the Kac drum viewer with the native Python solver.
rem Close this window to stop it.
cd /d "%~dp0"
where py >NUL 2>NUL
if %errorlevel%==0 (
    py -3 serve.py
) else (
    python serve.py
)
pause
