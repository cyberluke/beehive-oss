#requires -Version 7.0
<#
.SYNOPSIS
  Launch CyberLuke's Beehive Open Source Edition server with a local GGUF.

.EXAMPLE
  powershell -File scripts/launch-beehive.ps1 -ModelPath D:\models\aion\aion-q8_0.gguf
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [string]$Binary = (Join-Path $PSScriptRoot '..\build-oss-release\bin\beehive-server.exe'),
    [string]$HostName = '127.0.0.1',
    [int]$Port = 8123,
    [int]$ContextSize = 32768,
    [int]$GpuLayers = 99,
    [string]$Device = ''
)

$ErrorActionPreference = 'Stop'
$Binary = (Resolve-Path -LiteralPath $Binary).Path
if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model not found: $ModelPath"
}

$serverArgs = @(
    '-m', $ModelPath,
    '-c', "$ContextSize",
    '-ngl', "$GpuLayers",
    '--host', $HostName,
    '--port', "$Port"
)
if ($Device) {
    $serverArgs += @('--device', $Device)
}

Write-Host "Beehive server: $Binary"
Write-Host "Model: $ModelPath"
Write-Host "Endpoint: http://${HostName}:${Port}"
Write-Host ""

& $Binary @serverArgs
exit $LASTEXITCODE
