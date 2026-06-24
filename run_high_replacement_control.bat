@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "EVAL_SCRIPT=%PROJECT_ROOT%\high_replacement_control_eval.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\high_replacement_control"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

set "HIGH_H1_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w003_s30_lw12_s0\checkpoint_best.pth.tar"
set "HIGH_HX_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\fg_a02\fg_low_only\checkpoint_best_high.pth.tar"
set "LOW_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w005_s30_lw11_s0\checkpoint_best.pth.tar"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

echo H1 checkpoint: %HIGH_H1_CKPT%
echo HX checkpoint: %HIGH_HX_CKPT%
echo Low checkpoint: %LOW_CKPT%
echo.

call :run_eval ctrl_h1_p1 "%HIGH_H1_CKPT%" 0.65 1.0
call :run_eval ctrl_h1_p2 "%HIGH_H1_CKPT%" 0.70 1.2
call :run_eval ctrl_hx_p1 "%HIGH_HX_CKPT%" 0.65 1.0
call :run_eval ctrl_hx_p2 "%HIGH_HX_CKPT%" 0.70 1.2

echo.
echo High replacement control finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_eval
set "RUN_TAG=%~1"
set "HIGH_CKPT=%~2"
set "ALPHA=%~3"
set "LOW_SCALE=%~4"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"

echo ============================================================
echo Evaluating %RUN_TAG%
echo Console log: %LOG_FILE%

if not exist "%HIGH_CKPT%" (
  echo Missing high checkpoint: %HIGH_CKPT%
  echo %RUN_TAG%>> "%FAILED%"
  exit /b 0
)

if not exist "%LOW_CKPT%" (
  echo Missing low checkpoint: %LOW_CKPT%
  echo %RUN_TAG%>> "%FAILED%"
  exit /b 0
)

"%PYTHON%" "%EVAL_SCRIPT%" ^
  --dataset cub ^
  --clip_version ViT-B/16 ^
  --concept_name cub ^
  --device cuda ^
  --batch_size 128 ^
  --num_workers 8 ^
  --high_checkpoint "%HIGH_CKPT%" ^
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
