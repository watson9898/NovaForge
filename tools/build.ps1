$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$compiler = "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (!(Test-Path -LiteralPath $compiler)) {throw 'Compilador .NET Framework indisponível'}
& $compiler /nologo /target:exe /optimize+ /debug- "/win32icon:$PSScriptRoot\NovaForge.ico" "/out:$root\NovaForge.exe" "$PSScriptRoot\Launcher.cs"
if ($LASTEXITCODE -ne 0) {throw 'Falha ao compilar o lançador'}
