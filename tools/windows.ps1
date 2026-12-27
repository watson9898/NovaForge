param([switch]$Uninstall, [switch]$RegisterOnly)
$ErrorActionPreference = 'Stop'
$source = Split-Path -Parent $PSScriptRoot
$root = Join-Path $env:LOCALAPPDATA 'Programs\NovaForge'
$exe = Join-Path $root 'NovaForge.exe'
$key = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NovaForge'
$links = @([Environment]::GetFolderPath('DesktopDirectory'), [Environment]::GetFolderPath('Programs'))
$shell = New-Object -ComObject WScript.Shell
if ($Uninstall) {
    if ($source -ne $root -or (Get-ItemProperty -LiteralPath $key).InstallLocation -ne $root) {throw 'Local invalido'}
    Set-Location $env:LOCALAPPDATA
    $backup = Join-Path $env:LOCALAPPDATA ('NovaForge\Backup-' + (Get-Date -Format yyyyMMdd-HHmmss))
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $backup) | Out-Null
    if (Test-Path -LiteralPath $backup) {throw 'Backup ja existe'}
    Move-Item -LiteralPath $root -Destination $backup
    foreach ($dir in $links) {
        $path = Join-Path $dir 'NovaForge.lnk'
        if ((Test-Path -LiteralPath $path) -and $shell.CreateShortcut($path).TargetPath -eq $exe) {
            Remove-Item -LiteralPath $path
        }
    }
    Remove-Item -LiteralPath $key
    Write-Host "Aplicativo removido. Arquivos preservados em $backup"
    exit 0
}
if ($source -ne $root) {
    if (Test-Path -LiteralPath $root) {throw "Ja existe uma instalacao em $root"}
    $manifest = Join-Path $source 'MANIFEST.sha256'
    if (!(Test-Path -LiteralPath $manifest)) {throw 'Extraia o ZIP da release antes de instalar.'}
    $files = foreach ($line in Get-Content -LiteralPath $manifest) {
        if ($line -notmatch '^([a-f0-9]{64})  NovaForge/([a-zA-Z0-9_./-]+)$') {throw 'Manifesto invalido'}
        $hash = $Matches[1]
        $name = $Matches[2]
        if ($name.Contains('..') -or $name.StartsWith('/')) {throw 'Nome invalido'}
        $item = Join-Path $source $name
        if ((Get-FileHash -LiteralPath $item -Algorithm SHA256).Hash -ne $hash) {throw "Arquivo alterado: $name"}
        $name
    }
    foreach ($name in $files) {
        $dest = Join-Path $root $name
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null
        Copy-Item -LiteralPath (Join-Path $source $name) -Destination $dest
    }
}
Set-Location $root
if (!$RegisterOnly) {
    python -m venv .venv
    if ($LASTEXITCODE) {throw 'Instale o Python 3.11 a 3.13 no PATH.'}
    & '.\.venv\Scripts\python.exe' -m pip install -e '.[full]'
    if ($LASTEXITCODE) {throw "Verifique a internet e execute Instalar.cmd em $root"}
}
if (!(Test-Path -LiteralPath $exe)) {throw 'NovaForge.exe ausente'}
foreach ($dir in $links) {
    $link = $shell.CreateShortcut((Join-Path $dir 'NovaForge.lnk'))
    $link.TargetPath = $exe
    $link.WorkingDirectory = $root
    $link.IconLocation = "$exe,0"
    $link.Description = 'NovaForge - Engenharia e modelagem 3D'
    $link.Save()
}
New-Item -Path $key -Force | Out-Null
$values = @{
    DisplayName='NovaForge'
    DisplayVersion='5.0.0'
    DisplayIcon=$exe
    InstallLocation=$root
    UninstallString=('powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "' + $root + '\tools\windows.ps1" -Uninstall')
}
foreach ($name in $values.Keys) {
    New-ItemProperty -LiteralPath $key -Name $name -Value $values[$name] -Force | Out-Null
}
Write-Host "NovaForge instalado em $root"
