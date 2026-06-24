@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\distill_probe_100"
set "COMPLETED=%LOG_DIR%\completed_runs.txt"
set "FAILED=%LOG_DIR%\failed_runs.txt"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"
type nul > "%COMPLETED%"
type nul > "%FAILED%"

cd /d "%PROJECT_ROOT%"

for %%M in (kl_low_to_high ce_pseudo_low) do (
    for %%W in (0.01 0.03 0.05) do (
        set "RUN_TAG=distill_%%M_w%%W_e100_seed0"
        set "LOG_FILE=%LOG_DIR%\!RUN_TAG!.console.log"

        echo ============================================================
        echo Running !RUN_TAG!
        echo Console log: !LOG_FILE!

        "%PYTHON%" "%MAIN_SCRIPT%" ^
            --dataset cub ^
            --epochs 100 ^
            --high_text_mode raw ^
            --use_union_guidance ^
            --union_guidance_mode union ^
            --union_topk 5 ^
            --union_beta 0.1 ^
            --union_prompt_template "a photo of a bird called {}" ^
            --seed 0 ^
            --run_tag "!RUN_TAG!" ^
            --use_low_to_high_distill ^
            --distill_mode %%M ^
            --distill_weight %%W ^
            --distill_temperature 2.0 ^
            --distill_start_epoch 30 ^
            > "!LOG_FILE!" 2>&1

        if errorlevel 1 (
            echo !RUN_TAG!>> "%FAILED%"
            echo FAILED: !RUN_TAG!
        ) else (
            echo !RUN_TAG!>> "%COMPLETED%"
            echo COMPLETED: !RUN_TAG!
        )
    )
)

echo.
echo Distill probe finished.
echo Completed runs: %COMPLETED%
echo Failed runs:    %FAILED%
endlocal
