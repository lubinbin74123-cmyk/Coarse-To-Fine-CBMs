@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "EVAL_SCRIPT=%PROJECT_ROOT%\cross_checkpoint_temp_fusion_eval.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\cross_ckpt_temp_eval"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

set "HIGH_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_10\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w003_s30_lw12_s0\checkpoint_best.pth.tar"
set "LOW_CKPT=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_01\epoch100\union_experiments\union_guidance\mode_union\topk_5\beta_01\lp_w005_s30_lw11_s0\checkpoint_best.pth.tar"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

call :run_eval p1 0.65 1.0 08 0.8 08 0.8
call :run_eval p1 0.65 1.0 08 0.8 10 1.0
call :run_eval p1 0.65 1.0 08 0.8 12 1.2
call :run_eval p1 0.65 1.0 08 0.8 15 1.5
call :run_eval p1 0.65 1.0 10 1.0 08 0.8
call :run_eval p1 0.65 1.0 10 1.0 10 1.0
call :run_eval p1 0.65 1.0 10 1.0 12 1.2
call :run_eval p1 0.65 1.0 10 1.0 15 1.5
call :run_eval p1 0.65 1.0 12 1.2 08 0.8
call :run_eval p1 0.65 1.0 12 1.2 10 1.0
call :run_eval p1 0.65 1.0 12 1.2 12 1.2
call :run_eval p1 0.65 1.0 12 1.2 15 1.5
call :run_eval p1 0.65 1.0 15 1.5 08 0.8
call :run_eval p1 0.65 1.0 15 1.5 10 1.0
call :run_eval p1 0.65 1.0 15 1.5 12 1.2
call :run_eval p1 0.65 1.0 15 1.5 15 1.5
call :run_eval p2 0.70 1.2 08 0.8 08 0.8
call :run_eval p2 0.70 1.2 08 0.8 10 1.0
call :run_eval p2 0.70 1.2 08 0.8 12 1.2
call :run_eval p2 0.70 1.2 08 0.8 15 1.5
call :run_eval p2 0.70 1.2 10 1.0 08 0.8
call :run_eval p2 0.70 1.2 10 1.0 10 1.0
call :run_eval p2 0.70 1.2 10 1.0 12 1.2
call :run_eval p2 0.70 1.2 10 1.0 15 1.5
call :run_eval p2 0.70 1.2 12 1.2 08 0.8
call :run_eval p2 0.70 1.2 12 1.2 10 1.0
call :run_eval p2 0.70 1.2 12 1.2 12 1.2
call :run_eval p2 0.70 1.2 12 1.2 15 1.5
call :run_eval p2 0.70 1.2 15 1.5 08 0.8
call :run_eval p2 0.70 1.2 15 1.5 10 1.0
call :run_eval p2 0.70 1.2 15 1.5 12 1.2
call :run_eval p2 0.70 1.2 15 1.5 15 1.5

echo.
echo Cross-checkpoint temp eval finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
exit /b 0

:run_eval
set "PROFILE=%~1"
set "ALPHA=%~2"
set "LOW_SCALE=%~3"
set "TH_CODE=%~4"
set "TH=%~5"
set "TL_CODE=%~6"
set "TL=%~7"
set "RUN_TAG=tc_%PROFILE%_h%TH_CODE%_l%TL_CODE%"
set "LOG_FILE=%LOG_DIR%\%RUN_TAG%.log"

echo ============================================================
echo Evaluating %RUN_TAG%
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
  --fusion_profile %PROFILE% ^
  --fusion_alpha %ALPHA% ^
  --low_scale %LOW_SCALE% ^
  --T_high %TH% ^
  --T_low %TL% ^
  --run_tag %RUN_TAG% > "%LOG_FILE%" 2>&1

if errorlevel 1 (
  echo %RUN_TAG%>> "%FAILED%"
  echo FAILED: %RUN_TAG%
) else (
  echo %RUN_TAG%>> "%COMPLETED%"
  echo COMPLETED: %RUN_TAG%
)
exit /b 0
