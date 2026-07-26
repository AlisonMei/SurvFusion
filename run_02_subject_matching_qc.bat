@echo off
chcp 65001 >nul
cd /d "%~dp0.."

where Rscript >nul 2>nul
if errorlevel 1 (
    echo Rscript was not found.
    echo Install R and add Rscript to PATH, then run this file again.
    pause
    exit /b 1
)

Rscript scripts\01_export_rds_to_csv.R data\raw_rds data\exported_csv
if errorlevel 1 goto :error

echo.
echo RDS export completed.
pause
exit /b 0

:error
echo.
echo RDS export failed.
pause
exit /b 1
