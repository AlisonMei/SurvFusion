@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%~dp0_python_env.bat"
if errorlevel 1 goto :error

%PYTHON_CMD% scripts\05_impute_and_clean_workbook.py
if errorlevel 1 goto :error

echo.
echo Imputation and workbook cleaning completed.
pause
exit /b 0

:error
echo.
echo Imputation and workbook cleaning failed.
pause
exit /b 1
