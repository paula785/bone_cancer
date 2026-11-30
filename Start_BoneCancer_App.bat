@echo off
setlocal
title BoneScan PACS - Active Server (Close Window to Shutdown All Models)
cd /d "%~dp0"

echo Starting BoneScan PACS (BTXRD Bone Cancer Models + Backend + Web UI)...
echo Close this terminal window or press CTRL+C to shut down the server and unload all models.
echo.

where python >nul 2>nul
if %errorlevel% equ 0 (
    python run_app.py %*
) else (
    where py >nul 2>nul
    if %errorlevel% equ 0 (
        py -3 run_app.py %*
    ) else (
        echo ERROR: Python was not found in PATH. Please install Python 3.10+ and try again.
        pause
        exit /b 1
    )
)

set "EXIT_CODE=%errorlevel%"
if %EXIT_CODE% neq 0 if %EXIT_CODE% neq -1073741510 (
    echo.
    echo Server exited with an error. Check the output above.
    pause
)
