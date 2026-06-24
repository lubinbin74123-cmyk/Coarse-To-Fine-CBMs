@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=D:\Anaconda\envs\wood_env\python.exe"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\final_best_explainability"
set "LOG_FILE=%LOG_DIR%\final_best_explainability.log"
set "KMP_DUPLICATE_LIB_OK=TRUE"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
cd /d "%PROJECT_ROOT%"

echo Final best explainability started at %DATE% %TIME% > "%LOG_FILE%"

if not exist "%PYTHON%" (
  echo FAILED: Python environment missing: %PYTHON% >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\analyze_final_best_explainability.py" >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: analyze_final_best_explainability.py >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\summarize_final_best_explainability.py" >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: summarize_final_best_explainability.py >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

echo COMPLETED at %DATE% %TIME% >> "%LOG_FILE%"
echo COMPLETED. Log: %LOG_FILE%
exit /b 0
