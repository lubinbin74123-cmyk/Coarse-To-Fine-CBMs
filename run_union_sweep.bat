@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ============================================================
REM CFCBM CUB raw_only uncertainty-routing sweep
REM Short epoch validation: 100 epochs
REM High branch: raw high text baseline unchanged
REM Low branch: scan beta, top-k, temperature
REM ============================================================

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_uncertainty_routing.py"

set "DATASET=cub"
set "SAVE_DIR=saved_models"
set "EPOCHS=100"
set "HIGH_TEXT_MODE=raw"
set "UNION_GUIDANCE_MODE=raw_only"
set "UNCERTAINTY_SOURCE=raw"
set "UNION_PROMPT_TEMPLATE=a photo of a bird called {}"

set "TEMPLATE_RUN_DIR=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\cub_max\mask_True_tied\adam_0005_multiplier_5_0\kl_scale_00001_prior_00001\epoch100\union_experiments\ur\s_union\k5\t05\b01\ur_t05"
set "TEMPLATE_SNAPSHOT_DIR=%PROJECT_ROOT%\saved_models\cub\ViT-B_16\Raw\template_snapshots\ur_t05_template"
set "SWEEP_LOG_DIR=%PROJECT_ROOT%\batch_logs\raw_only_ur_epoch100"

if not exist "%SWEEP_LOG_DIR%" mkdir "%SWEEP_LOG_DIR%"

REM Snapshot current short-epoch experiment as a template backup.
REM Do not copy it into target run directories, because main_uncertainty_routing.py skips existing output folders.
if exist "%TEMPLATE_RUN_DIR%" (
    if not exist "%TEMPLATE_SNAPSHOT_DIR%" (
        xcopy "%TEMPLATE_RUN_DIR%" "%TEMPLATE_SNAPSHOT_DIR%\" /E /I /Y
    )
)

cd /d "%PROJECT_ROOT%"

for %%B in (0.2 0.3 0.4) do (
    for %%K in (5 7 10) do (
        for %%T in (0.2 0.5 0.8) do (
            set "BETA_TAG=%%B"
            set "TEMP_TAG=%%T"
            set "BETA_TAG=!BETA_TAG:.=!"
            set "TEMP_TAG=!TEMP_TAG:.=!"
            set "RUN_TAG=ur_beta!BETA_TAG!_k%%K_t!TEMP_TAG!"

            REM ============================================================
            REM Run: !RUN_TAG!
            REM union_beta / uncertainty_beta = %%B
            REM union_topk / uncertainty_topk = %%K
            REM temperature = %%T
            REM mode = raw_only, uncertainty_source = raw
            REM Outputs are created by main_uncertainty_routing.py under:
            REM saved_models\cub\ViT-B_16\Raw\...\epoch100\union_experiments\ur\s_raw\k%%K\t!TEMP_TAG!\b!BETA_TAG!\!RUN_TAG!\
            REM ============================================================

            "%PYTHON%" "%MAIN_SCRIPT%" ^
                --dataset "%DATASET%" ^
                --save_dir "%SAVE_DIR%" ^
                --epochs %EPOCHS% ^
                --high_text_mode "%HIGH_TEXT_MODE%" ^
                --use_union_guidance ^
                --use_uncertainty_routing ^
                --union_guidance_mode "%UNION_GUIDANCE_MODE%" ^
                --uncertainty_source "%UNCERTAINTY_SOURCE%" ^
                --union_topk %%K ^
                --uncertainty_topk %%K ^
                --union_beta %%B ^
                --uncertainty_beta %%B ^
                --uncertainty_temperature %%T ^
                --union_prompt_template "%UNION_PROMPT_TEMPLATE%" ^
                --run_tag "!RUN_TAG!" ^
                > "%SWEEP_LOG_DIR%\!RUN_TAG!.console.log" 2>&1

            if errorlevel 1 (
                echo FAILED: !RUN_TAG!>> "%SWEEP_LOG_DIR%\failed_runs.txt"
            ) else (
                echo DONE: !RUN_TAG!>> "%SWEEP_LOG_DIR%\completed_runs.txt"
            )
        )
    )
)

endlocal
