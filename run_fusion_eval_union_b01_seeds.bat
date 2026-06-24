@echo off
setlocal EnableExtensions

set "PYTHON=python"
set "LOG_DIR=batch_logs\fusion_eval_union_b01"
set "COMPLETED=%LOG_DIR%\completed_eval_runs.txt"
set "FAILED=%LOG_DIR%\failed_eval_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

call :run_eval 0
call :run_eval 1
call :run_eval 2

echo.
echo Fusion eval finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
exit /b 0

:run_eval
set "SEED=%~1"
set "RUN_TAG=union_k5_b01_e1000_seed%SEED%"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.eval.log"

echo ============================================================
echo Evaluating %RUN_TAG%
echo Console log: %LOG_FILE%

%PYTHON% main_union_guidance.py ^
  --dataset cub ^
  --epochs 1000 ^
  --high_text_mode raw ^
  --use_union_guidance ^
  --union_guidance_mode union ^
  --union_topk 5 ^
  --union_beta 0.1 ^
  --union_prompt_template "a photo of a bird called {}" ^
  --seed %SEED% ^
  --run_tag %RUN_TAG% ^
  --use_late_fusion ^
  --fusion_alpha 0.7 ^
  --use_confidence_routing ^
  --confidence_threshold 0.6 ^
  --eval > "%LOG_FILE%" 2>&1

if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
