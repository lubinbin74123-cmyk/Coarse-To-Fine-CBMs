@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=D:\Anaconda\envs\wood_env\python.exe"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\final_best_explainability_rb_a70_s10"
set "LOG_FILE=%LOG_DIR%\final_best_explainability_rb_a70_s10.log"
set "OUT_DIR=%PROJECT_ROOT%\analysis_outputs\final_best_explainability_rb_a70_s10"
set "KMP_DUPLICATE_LIB_OK=TRUE"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
cd /d "%PROJECT_ROOT%"

echo Final best explainability rb_a70_s10 started at %DATE% %TIME% > "%LOG_FILE%"

if not exist "%PYTHON%" (
  echo FAILED: Python environment missing: %PYTHON% >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\analyze_final_best_explainability.py" ^
  --output-dir "%OUT_DIR%" ^
  --fusion_alpha 0.70 ^
  --low_scale 1.0 ^
  --case-limit 20 ^
  --faithfulness-limit 20 >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: analyze_final_best_explainability.py rb_a70_s10 >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\summarize_final_best_explainability.py" ^
  --output-dir "%OUT_DIR%" ^
  --run-tag rb_a70_s10 ^
  --alpha 0.70 ^
  --low-scale 1.0 ^
  --config-name rb_a70_s10 >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: summarize_final_best_explainability.py rb_a70_s10 >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

"%PYTHON%" "%PROJECT_ROOT%\summarize_final_best_explainability_rb_a70_s10.py" >> "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo FAILED: summarize_final_best_explainability_rb_a70_s10.py >> "%LOG_FILE%"
  echo FAILED. See %LOG_FILE%
  exit /b 1
)

echo COMPLETED at %DATE% %TIME% >> "%LOG_FILE%"
echo COMPLETED. Log: %LOG_FILE%
exit /b 0
