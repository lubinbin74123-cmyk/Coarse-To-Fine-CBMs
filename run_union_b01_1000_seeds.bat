@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM Repeat the best union-guidance setting with multiple seeds.
REM High branch remains raw high text; only the seed changes.

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"
set "MAIN_SCRIPT=%PROJECT_ROOT%\main_union_guidance.py"
set "LOG_DIR=%PROJECT_ROOT%\batch_logs\union_b01_1000_seeds"

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

cd /d "%PROJECT_ROOT%"

for %%S in (0 1 2) do (
    set "RUN_TAG=union_k5_b01_e1000_seed%%S"

    echo Running !RUN_TAG!

    "%PYTHON%" "%MAIN_SCRIPT%" ^
        --dataset cub ^
        --epochs 1000 ^
        --high_text_mode raw ^
        --use_union_guidance ^
        --union_guidance_mode union ^
        --union_topk 5 ^
        --union_beta 0.1 ^
        --union_prompt_template "a photo of a bird called {}" ^
        --seed %%S ^
        --run_tag "!RUN_TAG!" ^
        > "%LOG_DIR%\!RUN_TAG!.console.log" 2>&1

    if errorlevel 1 (
        echo FAILED: !RUN_TAG!>> "%LOG_DIR%\failed_runs.txt"
    ) else (
        echo DONE: !RUN_TAG!>> "%LOG_DIR%\completed_runs.txt"
    )
)

endlocal
