@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\best_cross_ckpt_analysis"
set "LOG_FILE=%LOG_DIR%\best_casebook.log"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

cd /d "%PROJECT_ROOT%"

"%PYTHON%" "%PROJECT_ROOT%\analyze_best_cross_ckpt_cases.py" > "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: best cross-checkpoint casebook
  exit /b 1
)

echo COMPLETED: best cross-checkpoint casebook
echo Log: %LOG_FILE%
exit /b 0
