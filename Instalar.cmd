@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0tools\windows.ps1"
if errorlevel 1 echo Falha ao instalar. Confira as mensagens acima.
pause
