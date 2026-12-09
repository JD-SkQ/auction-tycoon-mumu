[CmdletBinding()]
param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:17824'
$root = $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw '请按 README 创建 .venv 并安装依赖'
}

function Test-Panel {
    try {
        return (Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 1).app -eq 'mumu-control'
    } catch {
        return $false
    }
}

if (-not (Test-Panel)) {
    $console = Join-Path $root 'mumu_console.py'
    $entry = Join-Path $root 'mumu_control_panel.py'
    $log = Join-Path $root '控制面板.log'
    $arguments = @('-B', '-u', '-X', 'utf8', $console, '--title', '拍卖大亨控制面板', '--log', $log,
        '--', $python, '-B', '-u', '-X', 'utf8', $entry)
    $quoted = foreach ($arg in $arguments) { '"' + ($arg -replace '(\\+)$', '$1$1') + '"' }
    $process = Start-Process -FilePath $python -ArgumentList $quoted -WorkingDirectory $root -WindowStyle Normal -PassThru
    $ready = $false
    for ($attempt = 0; $attempt -lt 32; $attempt++) {
        if (Test-Panel) { $ready = $true; break }
        if ($process.HasExited) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready) { throw "控制台未启动，请查看 $log" }
}

if (-not $NoBrowser) { Start-Process -FilePath "$url/" }
Write-Output "$url/"
