[CmdletBinding()]
param(
    [switch]$Check,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$root = $PSScriptRoot
if (-not $Python) { $Python = Join-Path $root '.venv\Scripts\python.exe' }
$outputs = Join-Path $root 'outputs'
$active = Join-Path $outputs '自动对局'
$console = Join-Path $root 'mumu_console.py'
$entry = Join-Path $root 'mumu_live_batch.py'
$publicConfig = Join-Path $active '大众场模型发布配置.json'
$eliteConfig = Join-Path $active '新贵场模型发布配置.json'
foreach ($path in @($Python, $console, $entry, $publicConfig, $eliteConfig)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "缺少运行文件 $path" }
}

$pythonName = [System.IO.Path]::GetFileName($Python)
$running = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq $pythonName -and $_.CommandLine `
        -and $_.CommandLine.IndexOf($console, [StringComparison]::OrdinalIgnoreCase) -lt 0 `
        -and $_.CommandLine.IndexOf($entry, [StringComparison]::OrdinalIgnoreCase) -ge 0 `
        -and $_.CommandLine.IndexOf($active, [StringComparison]::OrdinalIgnoreCase) -ge 0 `
        -and $_.CommandLine -match '(?:^|[\s"])--autoplay(?:[\s"]|$)'
})
if ($running) {
    [pscustomobject]@{任务='自动对局'; 状态='运行中'; PID=($running.ProcessId -join ', ')}
    return
}
if ($Check) {
    [pscustomobject]@{任务='自动对局'; 状态='待启动'; PID=$null}
    return
}
if (Test-Path -LiteralPath (Join-Path $active 'stop')) {
    throw "自动对局目录存在停止标记 $(Join-Path $active 'stop')"
}
$tag = '自动对局-{0}' -f (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
$arguments = @('-B', '-u', '-X', 'utf8', $console, '--title', '拍卖大亨 · 自动对局',
    '--log', (Join-Path $root ($tag+'.log')), '--', $Python, '-B', '-u', '-X', 'utf8', $entry,
    '--autoplay', '--panel-device', '--elite-bargain-cap', '2000000', '--elite-floor', '3000000',
    '--elite-release-config', $eliteConfig, '--output', $active,
    '--sample', '.35', '--public-role', '佩洛伊斯', '--elite-role', '艾莲')
$quoted = foreach ($arg in $arguments) { '"' + ($arg -replace '(\\+)$', '$1$1') + '"' }
$child = Start-Process -FilePath $Python -ArgumentList $quoted -WorkingDirectory $root -WindowStyle Normal -PassThru
$child.Id | Set-Content -LiteralPath (Join-Path $active 'batch-console.pid') -Encoding Ascii
[pscustomobject]@{任务='自动对局'; 状态='已启动'; PID=$child.Id}
