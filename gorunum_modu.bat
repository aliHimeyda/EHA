@echo off
rem Gorunum modunu degistirir (backend\.env -> EHA_DISPLAY) ve API'yi yeniden baslatir.
rem Kullanim: gorunum_modu.bat            (menu)
rem           gorunum_modu.bat ict        (dogrudan: direct / flame / remesh / ict)
setlocal
cd /d "%~dp0"
set MOD=%~1
if not "%MOD%"=="" goto uygula
echo.
echo   1  direct  - A durumu: yalniz V20.2 yuzeyi (varsayilan)
echo   2  flame   - V20.2 sekli temiz FLAME aginda + FLAME UV dokusu
echo   3  remesh  - sablonsuz: V20.2 yeniden orulur, UV kisi basina (~40 sn ek)
echo   4  ict     - ICT-FaceKit tasiyici + ICT UV dokusu
echo.
choice /c 1234 /n /m "Mod sec [1-4]: "
if errorlevel 4 (set MOD=ict& goto uygula)
if errorlevel 3 (set MOD=remesh& goto uygula)
if errorlevel 2 (set MOD=flame& goto uygula)
set MOD=direct
:uygula
powershell -NoProfile -Command "$p='backend\.env'; $c=[IO.File]::ReadAllLines($p); $f=$false; $c=@($c | ForEach-Object { if ($_ -match '^EHA_DISPLAY=') { $f=$true; 'EHA_DISPLAY=%MOD%' } else { $_ } }); if (-not $f) { $c += 'EHA_DISPLAY=%MOD%' }; [IO.File]::WriteAllLines((Resolve-Path $p), $c, (New-Object Text.UTF8Encoding $false))"
echo Gorunum modu: %MOD%
echo API yeniden baslatiliyor...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8010 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }"
timeout /t 2 /nobreak >nul
call "%~dp0uygulamayi_baslat.bat"
echo Not: yeni mod yalniz yeni yuklenen fotograflar icin gecerli.
endlocal
