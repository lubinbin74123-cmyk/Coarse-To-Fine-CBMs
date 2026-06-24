@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=D:\Anaconda\envs\wood_env\python.exe"
set "EVAL_SCRIPT=%PROJECT_ROOT%\selective_rescue_eval.py"
set "SUMMARY_SCRIPT=%PROJECT_ROOT%\summarize_selective_rescue.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\selective_rescue"
set "OUT_ROOT=%PROJECT_ROOT%\analysis_outputs\selective_rescue"
set "BEST_SCALE_FILE=%PROJECT_ROOT%\analysis_outputs\low_scale_sweep\best_low_scale_value.txt"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"
set "KMP_DUPLICATE_LIB_OK=TRUE"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if not exist "%OUT_ROOT%" mkdir "%OUT_ROOT%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"
cd /d "%PROJECT_ROOT%"

set "LOW_SCALE=1.0"
if exist "%BEST_SCALE_FILE%" (
  for /f "usebackq delims=" %%S in ("%BEST_SCALE_FILE%") do set "LOW_SCALE=%%S"
)
echo selective rescue low_scale=%LOW_SCALE%

call :run_eval sr_h15_l30 0.15 0.30
call :run_eval sr_h15_l35 0.15 0.35
call :run_eval sr_h15_l40 0.15 0.40
call :run_eval sr_h20_l30 0.20 0.30
call :run_eval sr_h20_l35 0.20 0.35
call :run_eval sr_h20_l40 0.20 0.40
call :run_eval sr_h25_l30 0.25 0.30
call :run_eval sr_h25_l35 0.25 0.35
call :run_eval sr_h25_l40 0.25 0.40

"%PYTHON%" "%SUMMARY_SCRIPT%" > "%LOG_DIR%\summary.log" 2>&1
if errorlevel 1 (
  echo summarize_failed>> "%FAILED%"
  echo FAILED: summarize_selective_rescue.py
  exit /b 1
)

echo Selective rescue finished.
exit /b 0

:run_eval
set "RUN_TAG=%~1"
set "TAU_H=%~2"
set "TAU_L=%~3"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"
echo Evaluating %RUN_TAG% tau_h=%TAU_H% tau_l=%TAU_L%
"%PYTHON%" "%EVAL_SCRIPT%" ^
  --mode selective ^
  --run_tag %RUN_TAG% ^
  --output-root "%OUT_ROOT%" ^
  --fusion_alpha 0.70 ^
  --low_scale %LOW_SCALE% ^
  --tau_h %TAU_H% ^
  --tau_l %TAU_L% > "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
goto :eof
