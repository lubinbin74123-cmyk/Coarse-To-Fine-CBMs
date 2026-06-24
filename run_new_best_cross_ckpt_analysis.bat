@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\new_best_cross_ckpt_analysis"
set "LOG_FILE=%LOG_DIR%\best80_casebook.log"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

cd /d "%PROJECT_ROOT%"

echo Running new best cross-checkpoint casebook > "%LOG_FILE%"
echo Started at %DATE% %TIME% >> "%LOG_FILE%"

"%PYTHON%" "%PROJECT_ROOT%\analyze_new_best_cross_ckpt_cases.py" >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: new best cross-checkpoint casebook
  echo FAILED: analyze_new_best_cross_ckpt_cases.py >> "%LOG_FILE%"
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\summarize_new_best_cross_ckpt_cases.py" >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: new best cross-checkpoint casebook summary
  echo FAILED: summarize_new_best_cross_ckpt_cases.py >> "%LOG_FILE%"
  exit /b 1
)

echo COMPLETED: new best cross-checkpoint casebook
echo Log: %LOG_FILE%
exit /b 0
