@echo off
rem Starts the web app in your browser.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please run setup.bat first.
    pause
    exit /b 1
)
echo The app will open in your browser. Keep this window open.
echo To stop the app, press Ctrl+C or close this window.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
