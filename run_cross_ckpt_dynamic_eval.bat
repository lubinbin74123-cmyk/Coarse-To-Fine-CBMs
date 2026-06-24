@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "EVAL_SCRIPT=%PROJECT_ROOT%\cross_checkpoint_dynamic_fusion_eval.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\cross_ckpt_dynamic_eval"
set "SUMMARY=%PROJECT_ROOT%\analysis_outputs\cross_ckpt_pair_search_summary.csv"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

if not exist "%SUMMARY%" (
  echo Pair search summary not found: %SUMMARY%
  echo dy_p1>> "%FAILED%"
  echo dy_p2>> "%FAILED%"
  echo dy_p3>> "%FAILED%"
  exit /b 1
)

"%PYTHON%" "%EVAL_SCRIPT%" ^
  --dataset cub ^
  --clip_version ViT-B/16 ^
  --concept_name cub ^
  --device cuda ^
  --batch_size 128 ^
  --num_workers 8 ^
  --high_prior 10 ^
  --low_prior 01 ^
  --epochs 100 ^
  --high_text_mode raw ^
  --union_topk 5 ^
  --union_beta 0.1 ^
  --union_guidance_mode union ^
  --union_prompt_template "a photo of a bird called {}" ^
  --alpha_base 0.65 ^
  --low_scale 1.0 ^
  --pair-summary "%SUMMARY%" ^
  --top-k 3 > "%LOG_DIR%\dynamic_eval.log" 2>&1

if errorlevel 1 (
  echo dy_p1>> "%FAILED%"
  echo dy_p2>> "%FAILED%"
  echo dy_p3>> "%FAILED%"
  echo FAILED: dynamic eval
) else (
  echo dy_p1>> "%COMPLETED%"
  echo dy_p2>> "%COMPLETED%"
  echo dy_p3>> "%COMPLETED%"
  echo COMPLETED: dynamic eval
)
exit /b 0
