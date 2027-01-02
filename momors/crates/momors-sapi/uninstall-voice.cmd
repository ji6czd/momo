@echo off
rem Remove the SAPI 5 voice "Momo Koyori" from this PC.
chcp 65001 >nul
if exist "%~dp0sapi\install.ps1" goto run
echo ZIP ファイルをすべて展開してから、もう一度実行してください。
pause
exit /b 1
:run
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0sapi\install.ps1" -Uninstall
pause
