@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%~dp0_python_env.bat"
if errorlevel 1 goto :error

%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 goto :error

%PYTHON_CMD% scripts\03_build_matched_tcga_workbook.py
if errorlevel 1 goto :error

%PYTHON_CMD% scripts\04_summarize_clinical_data.py
if errorlevel 1 goto :error

%PYTHON_CMD% scripts\05_impute_and_clean_workbook.py
if errorlevel 1 goto :error

echo.
echo TCGA workbook pipeline completed.
pause
exit /b 0

:error
echo.
echo The TCGA pipeline stopped because one step failed.
pause
exit /b 1
