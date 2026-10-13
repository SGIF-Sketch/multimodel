@echo off
cd /d "%~dp0..\.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%cd%\open_platform.ps1"
if errorlevel 1 pause
