@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM Small union-guidance ablation at 1000 epochs.
REM High branch remains raw high text; only beta/top-k low-branch guidance changes.

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\union_ablation_1000"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

cd /d "%PROJECT_ROOT%"

for %%K in (5 7) do (
    for %%B in (0.05 0.1 0.15) do (
        set "BETA_TAG=%%B"
        set "BETA_TAG=!BETA_TAG:.=!"
        set "RUN_TAG=union_k%%K_b!BETA_TAG!_e1000_seed0"

        echo Running !RUN_TAG!

        "%PYTHON%" "%MAIN_SCRIPT%" ^
            --dataset cub ^
            --epochs 1000 ^
            --high_text_mode raw ^
            --use_union_guidance ^
            --union_guidance_mode union ^
            --union_topk %%K ^
            --union_beta %%B ^
            --union_prompt_template "a photo of a bird called {}" ^
            --seed 0 ^
            --run_tag "!RUN_TAG!" ^
            > "%LOG_DIR%\!RUN_TAG!.console.log" 2>&1

        if errorlevel 1 (
            echo FAILED: !RUN_TAG!>> "%LOG_DIR%\failed_runs.txt"
        ) else (
            echo DONE: !RUN_TAG!>> "%LOG_DIR%\completed_runs.txt"
        )
    )
)

endlocal
