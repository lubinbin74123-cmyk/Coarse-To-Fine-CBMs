@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\high_route_long"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"
call "%PROJECT_ROOT%\set_prior_10.bat"
if errorlevel 1 exit /b 1

call :run_train 300 hh300_s0
call :run_train 500 hh500_s0

echo.
echo High route long training finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_train
set "EPOCHS=%~1"
set "RUN_TAG=%~2"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.console.log"

echo ============================================================
echo Running %RUN_TAG%
echo Console log: %LOG_FILE%

"%PYTHON%" "%MAIN_SCRIPT%" ^
  --dataset cub ^
  --epochs %EPOCHS% ^
  --high_text_mode raw ^
  --use_union_guidance ^
  --union_guidance_mode union ^
  --union_topk 5 ^
  --union_beta 0.1 ^
  --union_prompt_template "a photo of a bird called {}" ^
  --use_low_to_high_distill ^
  --distill_mode ce_pseudo_low ^
  --distill_weight 0.003 ^
  --distill_temperature 2.0 ^
  --distill_start_epoch 30 ^
  --pseudo_margin 0.10 ^
  --pseudo_min_low_conf 0.4 ^
  --pseudo_max_high_conf 0.8 ^
  --high_loss_weight 1.0 ^
  --low_loss_weight 1.2 ^
  --seed 0 ^
  --run_tag %RUN_TAG% ^
  > "%LOG_FILE%" 2>&1

if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
