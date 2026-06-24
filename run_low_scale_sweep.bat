@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=D:\Anaconda\envs\wood_env\python.exe"
set "EVAL_SCRIPT=%PROJECT_ROOT%\selective_rescue_eval.py"
set "SUMMARY_SCRIPT=%PROJECT_ROOT%\summarize_low_scale_sweep.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\low_scale_sweep"
set "OUT_ROOT=%PROJECT_ROOT%\analysis_outputs\low_scale_sweep"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"
set "KMP_DUPLICATE_LIB_OK=TRUE"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
if not exist "%OUT_ROOT%" mkdir "%OUT_ROOT%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"
cd /d "%PROJECT_ROOT%"

call :run_eval ls_a70_s06 0.60
call :run_eval ls_a70_s08 0.80
call :run_eval ls_a70_s09 0.90
call :run_eval ls_a70_s10 1.00
call :run_eval ls_a70_s11 1.10

"%PYTHON%" "%SUMMARY_SCRIPT%" > "%LOG_DIR%\summary.log" 2>&1
if errorlevel 1 (
  echo summarize_failed>> "%FAILED%"
  echo FAILED: summarize_low_scale_sweep.py
  exit /b 1
)

echo Low-scale sweep finished.
exit /b 0

:run_eval
set "RUN_TAG=%~1"
set "LOW_SCALE=%~2"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"
echo Evaluating %RUN_TAG% low_scale=%LOW_SCALE%
"%PYTHON%" "%EVAL_SCRIPT%" ^
  --mode plain ^
  --run_tag %RUN_TAG% ^
  --output-root "%OUT_ROOT%" ^
  --fusion_alpha 0.70 ^
  --low_scale %LOW_SCALE% > "%LOG_FILE%" 2>&1
if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
