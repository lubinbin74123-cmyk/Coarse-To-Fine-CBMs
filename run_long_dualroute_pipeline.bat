@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "PYTHON=python"

cd /d "%PROJECT_ROOT%"

call "%PROJECT_ROOT%\set_prior_10.bat"
if errorlevel 1 exit /b 1
call "%PROJECT_ROOT%\run_high_route_long.bat"
if errorlevel 1 exit /b 1

call "%PROJECT_ROOT%\set_prior_01.bat"
if errorlevel 1 exit /b 1
call "%PROJECT_ROOT%\run_low_route_long.bat"
if errorlevel 1 exit /b 1

call "%PROJECT_ROOT%\restore_priors.bat"
if errorlevel 1 exit /b 1

call "%PROJECT_ROOT%\run_cross_ckpt_long_eval.bat"
if errorlevel 1 exit /b 1

"%PYTHON%" "%PROJECT_ROOT%\summarize_cross_ckpt_long_eval.py"
if errorlevel 1 exit /b 1

echo.
echo Long dual-route pipeline finished.
endlocal
exit /b 0
