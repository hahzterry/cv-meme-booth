@echo off
REM One-click Windows launcher - opens the web studio by default
REM Options:
REM   run.bat              -> Open web studio in browser (default)
REM   run.bat --app        -> Open a standalone app window (Chrome/Edge)
REM   run.bat --desktop    -> Open OpenCV desktop interface
REM   run.bat --setup-only -> Install dependencies and AI models only
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM Default to --web unless another mode is selected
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

echo [setup] Python or uv not found on Windows - installing uv...
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --python 3.12
"%~dp0.venv\Scripts\python.exe" "%~dp0run.py" %DEFAULT_FLAG% %*

:end
if %ERRORLEVEL% neq 0 (
    echo.
    echo Program exited with error code %ERRORLEVEL%.
    pause
)
endlocal
