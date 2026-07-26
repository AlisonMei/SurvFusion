@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%~dp0_python_env.bat"
if errorlevel 1 goto :error

%PYTHON_CMD% scripts\02_check_subject_matching.py
if errorlevel 1 goto :error

echo.
echo Subject-matching QC completed.
pause
exit /b 0

:error
echo.
echo Subject-matching QC failed.
pause
exit /b 1
