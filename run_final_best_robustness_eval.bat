@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=D:\Anaconda\envs\wood_env\python.exe"
set "EVAL_SCRIPT=%PROJECT_ROOT%\final_best_robustness_eval.py"
set "SUMMARY_SCRIPT=%PROJECT_ROOT%\summarize_final_best_robustness.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\final_best_robustness"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"
set "KMP_DUPLICATE_LIB_OK=TRUE"

set "HIGH_HX_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\fg_a02\fg_low_only\checkpoint_best_high.pth.tar"
set "LOW_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w005_s30_lw11_s0\checkpoint_best.pth.tar"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

if not exist "%PYTHON%" (
  echo Missing Python environment: %PYTHON%
  exit /b 1
)

if not exist "%HIGH_HX_CKPT%" (
  echo Missing high checkpoint: %HIGH_HX_CKPT%
  exit /b 1
)

if not exist "%LOW_CKPT%" (
  echo Missing low checkpoint: %LOW_CKPT%
  exit /b 1
)

call :run_eval rb_a65_s10 0.65 1.0
call :run_eval rb_a65_s12 0.65 1.2
call :run_eval rb_a65_s14 0.65 1.4
call :run_eval rb_a70_s10 0.70 1.0
call :run_eval rb_a70_s12 0.70 1.2
call :run_eval rb_a70_s14 0.70 1.4
call :run_eval rb_a75_s10 0.75 1.0
call :run_eval rb_a75_s12 0.75 1.2
call :run_eval rb_a75_s14 0.75 1.4

"%PYTHON%" "%SUMMARY_SCRIPT%" > "%LOG_DIR%\summary.log" 2>&1
if errorlevel 1 (
  echo summarize_failed>> "%FAILED%"
  echo FAILED: summarize_final_best_robustness.py
  exit /b 1
)

echo Final best robustness finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
exit /b 0

:run_eval
set "RUN_TAG=%~1"
set "ALPHA=%~2"
set "LOW_SCALE=%~3"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"

echo ============================================================
echo Evaluating %RUN_TAG% alpha=%ALPHA% low_scale=%LOW_SCALE%
echo Console log: %LOG_FILE%

"%PYTHON%" "%EVAL_SCRIPT%" ^
  --dataset cub ^
  --clip_version ViT-B/16 ^
  --concept_name cub ^
  --device cuda ^
  --batch_size 128 ^
  --num_workers 8 ^
  --high_checkpoint "%HIGH_HX_CKPT%" ^
  --low_checkpoint "%LOW_CKPT%" ^
  --high_prior 10 ^
  --low_prior 01 ^
  --epochs 100 ^
  --high_text_mode raw ^
  --union_topk 5 ^
  --union_beta 0.1 ^
  --union_guidance_mode union ^
  --union_prompt_template "a photo of a bird called {}" ^
  --fusion_alpha %ALPHA% ^
  --low_scale %LOW_SCALE% ^
  --run_tag %RUN_TAG% > "%LOG_FILE%" 2>&1

if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
