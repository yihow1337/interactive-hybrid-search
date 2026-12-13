@echo off
rem Start the demo (double-click, or run "start.bat" / "start.bat -Port 8080" in a terminal).
rem Runs start.ps1 for this one process, so the PowerShell script policy of the machine is not changed.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if errorlevel 1 pause
