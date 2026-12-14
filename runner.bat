@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv-3.12\Scripts\python.exe"

if not exist "%PY%" (
    echo [runner] venv not found: %PY%
    echo [runner] expected Python 3.12 environment in .venv-3.12
    pause
    exit /b 1
)

"%PY%" "%~dp0__main__.py" %*
set "RC=%ERRORLEVEL%"

if not "%RC%"=="0" (
    echo.
    echo [runner] exit code %RC%
    pause
)

endlocal & exit /b %RC%
