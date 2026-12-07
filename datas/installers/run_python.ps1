param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArguments)
$ErrorActionPreference = 'Stop'
$runtimeRoot = $PSScriptRoot
$pythonRoot = Join-Path $runtimeRoot 'python'
foreach ($item in @{
    JUPYTER_CONFIG_DIR='config/jupyter'; JUPYTER_RUNTIME_DIR='cache/jupyter';
    IPYTHONDIR='cache/ipython'; MPLCONFIGDIR='cache/matplotlib'
}.GetEnumerator()) {
    $directory = Join-Path $runtimeRoot $item.Value
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    [Environment]::SetEnvironmentVariable($item.Key, $directory, 'Process')
}
$env:JUPYTER_DATA_DIR = Join-Path $pythonRoot 'share/jupyter'
$env:JUPYTER_PATH = Join-Path $pythonRoot 'share/jupyter'
$env:PROJ_NETWORK = 'OFF'
$env:PATH = $pythonRoot + ';' + (Join-Path $pythonRoot 'Scripts') + ';' + $env:PATH
& (Join-Path $pythonRoot 'python.exe') -X utf8 @PythonArguments
exit $LASTEXITCODE
