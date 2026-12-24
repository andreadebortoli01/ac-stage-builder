@echo off
rem Builds "AC Stage Builder.exe" (PyInstaller, one folder) and the Windows installer (Inno Setup 6).
cd /d "%~dp0\.."
python -c "from PIL import Image; Image.open('docs/logo.png').convert('RGBA').save('installer/app.ico', sizes=[(256,256),(64,64),(48,48),(32,32),(16,16)])"
python -m PyInstaller --noconfirm --clean --name "AC Stage Builder" --icon "%CD%\installer\app.ico" ^
  --distpath build\dist --workpath build\pyi --specpath build\pyi ^
  --paths tools --collect-data pyproj --collect-all imagecodecs --collect-all moderngl --collect-all glcontext --collect-all webview --hide-console hide-early --hidden-import winreg ^
  --add-data "%CD%\tools\*.py;tools" --add-data "%CD%\docs\logo.svg;docs" --add-data "%CD%\docs\manuale.html;docs" --add-data "%CD%\docs\manuale-gara.webp;docs" --add-data "%CD%\docs\fonts\*.*;docs\fonts" --add-data "%CD%\stages\*.json;stages" --add-data "%CD%\assets\*.*;assets" ^
  tools\app.py || exit /b 1
python installer\licenses.py "build\dist\AC Stage Builder\THIRD_PARTY_LICENSES.txt" || exit /b 1
copy /y LICENSE "build\dist\AC Stage Builder\LICENSE.txt" >nul
set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist %ISCC% set ISCC="%LocalAppData%\Programs\Inno Setup 6\ISCC.exe"
%ISCC% installer\setup.iss || exit /b 1
echo Done: build\installer\
