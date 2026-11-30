@echo off
rem Opens the Audio Analysis control room (dark GUI). Everything runs inside this folder.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo The project environment is missing. Run setup.ps1 first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -B "src\gui.py"
