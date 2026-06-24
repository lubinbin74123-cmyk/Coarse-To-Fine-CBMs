@echo off
setlocal EnableExtensions

set "PYTHON=python"
set "LOG_DIR=batch_logs\cross_ckpt_fusion_eval_refine"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

set "HIGH_CKPT=D:\pyCode\Coarse-To-Fine-CBMs\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w003_s30_lw12_s0\checkpoint_best.pth.tar"
set "LOW_CKPT=D:\pyCode\Coarse-To-Fine-CBMs\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w005_s30_lw11_s0\checkpoint_best.pth.tar"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

call :run_eval ccr_a065_s10 0.65 1.0
call :run_eval ccr_a065_s11 0.65 1.1
call :run_eval ccr_a065_s12 0.65 1.2
call :run_eval ccr_a065_s13 0.65 1.3
call :run_eval ccr_a070_s10 0.70 1.0
call :run_eval ccr_a070_s11 0.70 1.1
call :run_eval ccr_a070_s12 0.70 1.2
call :run_eval ccr_a070_s13 0.70 1.3
call :run_eval ccr_a075_s10 0.75 1.0
call :run_eval ccr_a075_s11 0.75 1.1
call :run_eval ccr_a075_s12 0.75 1.2
call :run_eval ccr_a075_s13 0.75 1.3

echo.
echo Cross-checkpoint fusion refine eval finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
exit /b 0

:run_eval
set "RUN_TAG=%~1"
set "ALPHA=%~2"
set "LOW_SCALE=%~3"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"

echo ============================================================
echo Evaluating %RUN_TAG%
echo Console log: %LOG_FILE%

%PYTHON% cross_checkpoint_fusion_eval.py ^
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
