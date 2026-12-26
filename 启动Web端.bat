@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0service_ctl.ps1" -Action start -Service web -OpenBrowser
echo.
pause
