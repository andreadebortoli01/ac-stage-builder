@echo off
cd /d "%~dp0"
python -c "import webview" 2>nul && (start "" pythonw tools\stage_gui.py & exit /b)
echo Creatore PS per Assetto Corsa - lascia aperta questa finestra
python tools\stage_gui.py
pause
