@echo off
rem Builds Cliptioner.exe + the Inno Setup installer.
rem Requires: .NET Framework (ships with Windows), uv or internet access,
rem           Inno Setup 6 (winget install JRSoftware.InnoSetup).
setlocal
cd /d "%~dp0\.."

echo [1/3] Compiling Cliptioner.exe launcher...
set "CSC=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if not exist "%CSC%" (echo csc.exe not found at %CSC% & exit /b 1)
"%CSC%" /nologo /target:winexe /platform:x64 /win32icon:branding\cliptioner.ico /out:installer\Cliptioner.exe installer\Cliptioner.cs
if errorlevel 1 (echo Launcher compile failed. & exit /b 1)

echo [2/3] Getting uv.exe...
if not exist installer\tools mkdir installer\tools
if exist installer\tools\uv.exe goto uv_done
set "UVSRC="
for /f "delims=" %%i in ('where uv 2^>nul') do if not defined UVSRC set "UVSRC=%%i"
if defined UVSRC (
    copy /y "%UVSRC%" installer\tools\uv.exe >nul
) else (
    echo Downloading uv...
    powershell -NoProfile -Command "Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile \"$env:TEMP\uv.zip\"; Expand-Archive \"$env:TEMP\uv.zip\" 'installer\tools' -Force; Remove-Item \"$env:TEMP\uv.zip\""
)
:uv_done
if not exist installer\tools\uv.exe (echo uv.exe missing. & exit /b 1)

echo [3/3] Building installer...
set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" set "ISCC=C:\Program Files\Inno Setup 6\ISCC.exe"
if not exist "%ISCC%" (
    echo Inno Setup 6 not found. Install it with: winget install JRSoftware.InnoSetup
    exit /b 1
)
"%ISCC%" installer\installer.iss
if errorlevel 1 (echo Installer build failed. & exit /b 1)

echo.
echo Done: installer_output\Cliptioner_Setup_1.1.1.exe
