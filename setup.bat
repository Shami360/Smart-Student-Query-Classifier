@echo off
rem Installs everything the project needs. Run this once.
cd /d "%~dp0"
set "PY="

rem Look for a supported Python version (3.12 to 3.15).
for %%V in (3.14 3.13 3.12 3.15) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 15))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo.
    echo Python 3.12, 3.13, 3.14 or 3.15 was not found.
    echo Please install Python first. See Step 1 in README.md
    pause
    exit /b 1
)

echo Using: %PY%
echo Creating the virtual environment...
%PY% -m venv .venv
if errorlevel 1 goto failed

echo Installing packages. This can take a few minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed

echo.
echo Setup finished. Now double-click run_app.bat
pause
exit /b 0

:failed
echo.
echo Something went wrong. Read the message above and see "Common problems" in README.md
pause
exit /b 1
