@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=D:\pyCode\Coarse-To-Fine-CBMs"
set "TARGET=%PROJECT_ROOT%\main_union_guidance.py"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$p = '%TARGET%';" ^
  "$new = '    priors = [1e-4, 1e-2, 0.1, 1.0]';" ^
  "$text = Get-Content -LiteralPath $p -Raw;" ^
  "if ($text -notmatch '(?m)^    priors = \[[^\r\n]*\]$') { Write-Error 'Expected priors line not found.'; exit 1 }" ^
  "$text = [regex]::Replace($text, '(?m)^    priors = \[[^\r\n]*\]$', $new, 1);" ^
  "Set-Content -LiteralPath $p -Value $text -NoNewline"

if errorlevel 1 (
  echo FAILED to restore priors
  exit /b 1
)

echo Restored main_union_guidance.py priors to [1e-4, 1e-2, 0.1, 1.0]
exit /b 0
