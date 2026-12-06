@echo off
rem 3B Burun Simulasyonu: API + arayuz acar, uygulama penceresinde gosterir.
rem Portlar: API 8010, arayuz 5180 (8000/5173 baska oturumlarda kullaniliyor olabilir).
setlocal
cd /d "%~dp0"
set EHA_PORT=8010
set EHA_CORS_ORIGINS=http://127.0.0.1:5180,http://localhost:5180
set API_PROXY_TARGET=http://127.0.0.1:8010

curl -s -o nul http://127.0.0.1:8010/health
if errorlevel 1 (
  echo API baslatiliyor - modeller GPU'ya yukleniyor, ~30 sn...
  start "EHA API" /min cmd /c ".venv\Scripts\python.exe -m backend.api"
)
curl -s -o nul http://127.0.0.1:5180/
if errorlevel 1 (
  echo Arayuz baslatiliyor...
  start "EHA Arayuz" /min cmd /c "cd frontend && npm run dev -- --host 127.0.0.1 --port 5180 --strictPort"
)

:bekle
curl -s -o nul http://127.0.0.1:8010/health
if errorlevel 1 ( timeout /t 2 /nobreak >nul & goto bekle )
curl -s -o nul http://127.0.0.1:5180/
if errorlevel 1 ( timeout /t 2 /nobreak >nul & goto bekle )

set EDGE=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe
if exist "%EDGE%" (
  start "" "%EDGE%" --app=http://127.0.0.1:5180/ --window-size=1400,900
) else (
  start "" http://127.0.0.1:5180/
)
echo Hazir. Kapatmak icin "EHA API" ve "EHA Arayuz" pencerelerini kapat.
endlocal
