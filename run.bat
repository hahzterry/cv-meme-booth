@echo off
REM Launcher 1-click cho Windows - uu tien mo Meme Booth Web tren trinh duyet
REM Tuy chon them:
REM   run.bat              -> Mo giao dien Web tren trinh duyet (mac dinh)
REM   run.bat --app        -> Mo cua so App rieng khong vien (Chrome/Edge)
REM   run.bat --desktop    -> Mo cua so Desktop OpenCV
REM   run.bat --setup-only -> Chi cai dependencies + model + anh meme
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM Uu tien --web neu khong truyen --web / --app / --desktop / --setup-only
set "DEFAULT_FLAG=--web"
for %%A in (%*) do (
    if /I "%%~A"=="--web" set "DEFAULT_FLAG="
    if /I "%%~A"=="--app" set "DEFAULT_FLAG="
    if /I "%%~A"=="--desktop" set "DEFAULT_FLAG="
    if /I "%%~A"=="--setup-only" set "DEFAULT_FLAG="
)

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

py -3 --version >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3 "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

python --version >nul 2>nul
if %ERRORLEVEL%==0 (
    python "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

where uv >nul 2>nul
if %ERRORLEVEL%==0 (
    uv sync --python 3.12
    "%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*
    goto :end
)

echo [setup] Chua thay Python hoac uv tren Windows - dang cai tu dong uv...
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --python 3.12
"%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*

:end
if %ERRORLEVEL% neq 0 (
    echo.
    echo Chuong trinh ket thuc voi ma loi %ERRORLEVEL%.
    pause
)
endlocal
