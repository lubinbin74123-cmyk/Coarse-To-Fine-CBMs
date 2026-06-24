@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "EVAL_SCRIPT=%PROJECT_ROOT%\cross_checkpoint_fusion_eval.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\cross_ckpt_long_eval"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

call :run_eval hh300_s0 ll300_s0 300 300 ccl_33
call :run_eval hh300_s0 ll500_s0 300 500 ccl_35
call :run_eval hh500_s0 ll300_s0 500 300 ccl_53
call :run_eval hh500_s0 ll500_s0 500 500 ccl_55

echo.
echo Cross-checkpoint long eval finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_eval
set "HIGH_TAG=%~1"
set "LOW_TAG=%~2"
set "HIGH_EPOCH=%~3"
set "LOW_EPOCH=%~4"
set "RUN_TAG=%~5"
set "HIGH_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\epoch%HIGH_EPOCH%\union_experiments\union_guidance\mode_union\topk_5\beta_01\%HIGH_TAG%\checkpoint_best.pth.tar"
set "LOW_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01\epoch%LOW_EPOCH%\union_experiments\union_guidance\mode_union\topk_5\beta_01\%LOW_TAG%\checkpoint_best.pth.tar"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"

echo ============================================================
echo Evaluating %RUN_TAG%
echo High checkpoint: %HIGH_CKPT%
echo Low checkpoint:  %LOW_CKPT%
echo Console log: %LOG_FILE%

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
  --fusion_alpha 0.65 ^
  --low_scale 1.0 ^
  --run_tag %RUN_TAG% > "%LOG_FILE%" 2>&1

if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
