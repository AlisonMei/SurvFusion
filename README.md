@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%~dp0_python_env.bat"
if errorlevel 1 goto :error

%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo.
echo Python dependencies are ready.
pause
exit /b 0

:error
echo.
echo Dependency installation failed.
pause
exit /b 1
