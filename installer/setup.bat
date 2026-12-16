@echo off
title Cliptioner Setup
if not exist "%~dp0installer\setup.ps1" (
    echo ERROR: "%~dp0installer\setup.ps1" not found.
    echo Run setup.bat from the installed Cliptioner folder, not the source installer subfolder.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\setup.ps1"
if %errorlevel% neq 0 (
    echo.
    echo Setup failed. Scroll up to see the error.
    pause
    exit /b 1
)
echo.
echo Cliptioner is ready. Launch it from the Start Menu or the desktop icon.
ping -n 5 127.0.0.1 >nul
