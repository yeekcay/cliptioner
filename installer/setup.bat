@echo off
title Cliptioner Setup
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\setup.ps1"
if errorlevel 1 (
    echo.
    echo Setup failed. Scroll up to see the error.
    pause
    exit /b 1
)
echo.
echo Cliptioner is ready. Launch it from the Start Menu or the desktop icon.
ping -n 5 127.0.0.1 >nul
