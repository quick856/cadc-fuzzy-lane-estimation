param([string]$RepositoryRoot = (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent))
$ErrorActionPreference = 'Stop'
$repoPath = [IO.Path]::GetFullPath($RepositoryRoot)
$installerPath = Join-Path $repoPath 'datas/installers'
$pythonPath = Join-Path $repoPath 'datas/runtime/python'
$pythonArchive = Join-Path $installerPath 'python-3.11.9-embed-amd64.zip'
$archiveSha = '009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b'
if ((Get-FileHash -LiteralPath $pythonArchive -Algorithm SHA256).Hash.ToLower() -ne $archiveSha) {
    throw 'The included CPython archive failed its SHA256 check.'
}
$inventory = Get-Content -LiteralPath (Join-Path $installerPath 'wheel_inventory.json') -Raw | ConvertFrom-Json
foreach ($package in $inventory.packages) {
    $wheel = Join-Path (Join-Path $installerPath 'wheelhouse') $package.file
    if ((Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash.ToLower() -ne $package.sha256) {
        throw ('Wheel SHA256 check failed: ' + $package.file)
    }
}
New-Item -ItemType Directory -Path $pythonPath -Force | Out-Null
Expand-Archive -LiteralPath $pythonArchive -DestinationPath $pythonPath -Force
$sitePath = Join-Path $pythonPath 'Lib/site-packages'
New-Item -ItemType Directory -Path $sitePath -Force | Out-Null
$pth = "python311.zip`n.`nLib\site-packages`nLib\site-packages\win32`nLib\site-packages\win32\lib`nLib\site-packages\Pythonwin`nLib\site-packages\pywin32_system32`n..\..\..`n"
[IO.File]::WriteAllText((Join-Path $pythonPath 'python311._pth'), $pth, [Text.UTF8Encoding]::new($false))
$pythonExe = Join-Path $pythonPath 'python.exe'
$pipWheel = Join-Path $installerPath 'wheelhouse/pip-24.3.1-py3-none-any.whl'
& $pythonExe -c 'import sys,zipfile;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' $pipWheel $sitePath
if ($LASTEXITCODE -ne 0) { throw 'Cannot bootstrap the vendored package installer.' }
# Installation is confined to the application's private prefix and uses only local wheels.
& $pythonExe -m pip install --no-index --find-links (Join-Path $installerPath 'wheelhouse') --no-deps --require-hashes --ignore-installed --no-compile --no-warn-script-location --disable-pip-version-check --prefix $pythonPath -r (Join-Path $installerPath 'requirements-win64-py311.lock')
if ($LASTEXITCODE -ne 0) { throw 'Offline dependency installation failed.' }
Copy-Item -LiteralPath (Join-Path $installerPath 'sitecustomize.py') -Destination (Join-Path $sitePath 'sitecustomize.py') -Force
if (Test-Path -LiteralPath (Join-Path $installerPath 'run_python.ps1')) {
    Copy-Item -LiteralPath (Join-Path $installerPath 'run_python.ps1') -Destination (Join-Path $repoPath 'datas/runtime/run_python.ps1') -Force
}
& $pythonExe -m pip check --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { throw 'The installed dependency versions are inconsistent.' }
Write-Output ('Offline runtime ready: ' + $pythonExe)
