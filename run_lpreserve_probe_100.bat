@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\lpreserve_probe_100"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

call :run_probe 0.001 30 1.0 lp_w001_s30_lw10_s0
call :run_probe 0.001 30 1.1 lp_w001_s30_lw11_s0
call :run_probe 0.001 30 1.2 lp_w001_s30_lw12_s0
call :run_probe 0.001 60 1.0 lp_w001_s60_lw10_s0
call :run_probe 0.001 60 1.1 lp_w001_s60_lw11_s0
call :run_probe 0.001 60 1.2 lp_w001_s60_lw12_s0
call :run_probe 0.003 30 1.0 lp_w003_s30_lw10_s0
call :run_probe 0.003 30 1.1 lp_w003_s30_lw11_s0
call :run_probe 0.003 30 1.2 lp_w003_s30_lw12_s0
call :run_probe 0.003 60 1.0 lp_w003_s60_lw10_s0
call :run_probe 0.003 60 1.1 lp_w003_s60_lw11_s0
call :run_probe 0.003 60 1.2 lp_w003_s60_lw12_s0
call :run_probe 0.005 30 1.0 lp_w005_s30_lw10_s0
call :run_probe 0.005 30 1.1 lp_w005_s30_lw11_s0
call :run_probe 0.005 30 1.2 lp_w005_s30_lw12_s0
call :run_probe 0.005 60 1.0 lp_w005_s60_lw10_s0
call :run_probe 0.005 60 1.1 lp_w005_s60_lw11_s0
call :run_probe 0.005 60 1.2 lp_w005_s60_lw12_s0

echo.
echo Low-preserving selective pseudo probe finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_probe
set "WEIGHT=%~1"
set "START_EPOCH=%~2"
set "LOW_WEIGHT=%~3"
set "RUN_TAG=%~4"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.console.log"

echo ============================================================
echo Running %RUN_TAG%
echo Console log: %LOG_FILE%

"%PYTHON%" "%MAIN_SCRIPT%" ^
  --dataset cub ^
  --epochs 100 ^
  --high_text_mode raw ^
  --use_union_guidance ^
  --union_guidance_mode union ^
  --union_topk 5 ^
  --union_beta 0.1 ^
  --union_prompt_template "a photo of a bird called {}" ^
  --use_low_to_high_distill ^
  --distill_mode ce_pseudo_low ^
  --distill_weight %WEIGHT% ^
  --distill_temperature 2.0 ^
  --distill_start_epoch %START_EPOCH% ^
  --pseudo_margin 0.10 ^
  --pseudo_min_low_conf 0.4 ^
  --pseudo_max_high_conf 0.8 ^
  --high_loss_weight 1.0 ^
  --low_loss_weight %LOW_WEIGHT% ^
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
