@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\selective_pseudo_probe_100_relaxed"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

call :run_probe 0.005 0.05 0.3 spr_w0005_m005_l03_s0
call :run_probe 0.005 0.05 0.4 spr_w0005_m005_l04_s0
call :run_probe 0.005 0.10 0.3 spr_w0005_m010_l03_s0
call :run_probe 0.005 0.10 0.4 spr_w0005_m010_l04_s0
call :run_probe 0.005 0.15 0.3 spr_w0005_m015_l03_s0
call :run_probe 0.005 0.15 0.4 spr_w0005_m015_l04_s0
call :run_probe 0.01 0.05 0.3 spr_w001_m005_l03_s0
call :run_probe 0.01 0.05 0.4 spr_w001_m005_l04_s0
call :run_probe 0.01 0.10 0.3 spr_w001_m010_l03_s0
call :run_probe 0.01 0.10 0.4 spr_w001_m010_l04_s0
call :run_probe 0.01 0.15 0.3 spr_w001_m015_l03_s0
call :run_probe 0.01 0.15 0.4 spr_w001_m015_l04_s0
call :run_probe 0.02 0.05 0.3 spr_w002_m005_l03_s0
call :run_probe 0.02 0.05 0.4 spr_w002_m005_l04_s0
call :run_probe 0.02 0.10 0.3 spr_w002_m010_l03_s0
call :run_probe 0.02 0.10 0.4 spr_w002_m010_l04_s0
call :run_probe 0.02 0.15 0.3 spr_w002_m015_l03_s0
call :run_probe 0.02 0.15 0.4 spr_w002_m015_l04_s0

echo.
echo Relaxed selective pseudo probe finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_probe
set "WEIGHT=%~1"
set "MARGIN=%~2"
set "MIN_LOW_CONF=%~3"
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
  --distill_start_epoch 30 ^
  --pseudo_margin %MARGIN% ^
  --pseudo_min_low_conf %MIN_LOW_CONF% ^
  --pseudo_max_high_conf 0.8 ^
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
