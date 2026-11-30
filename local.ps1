$ErrorActionPreference = 'Stop'
if ((Get-Location).Path -ne $PSScriptRoot) { throw 'Start in the project directory.' }
function Assert-LocalTree([string]$folder) {
    foreach ($item in [IO.DirectoryInfo]::new($folder).EnumerateFileSystemInfos()) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point rejected: $($item.FullName)" }
        if (($item -is [IO.DirectoryInfo]) -and $item.Name -notin @('.git')) { Assert-LocalTree $item.FullName }
    }
}
Assert-LocalTree $PSScriptRoot
foreach ($entry in @{
 TEMP='temp'; TMP='temp'; TMPDIR='temp'; PIP_CACHE_DIR='cache/pip'; HF_HOME='cache/hf'; TORCH_HOME='cache/torch'; XDG_CACHE_HOME='cache'; MPLCONFIGDIR='cache/mpl'; NUMBA_CACHE_DIR='cache/numba'; KERAS_HOME='cache/keras'; HOME='cache/home'; USERPROFILE='cache/home'; APPDATA='cache/appdata'; LOCALAPPDATA='cache/local'; CUDA_CACHE_PATH='cache/cuda'; TORCHINDUCTOR_CACHE_DIR='cache/inductor'
}.GetEnumerator()) {
    $location = Join-Path $PSScriptRoot $entry.Value
    [IO.Directory]::CreateDirectory($location) | Out-Null
    [Environment]::SetEnvironmentVariable($entry.Key,$location,'Process')
}
$env:PIP_CONFIG_FILE='NUL'
$env:PIP_DISABLE_PIP_VERSION_CHECK='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONPATH=''
$env:PYANNOTE_METRICS_ENABLED='0'
$env:HF_HUB_DISABLE_TELEMETRY='1'
$env:HF_HUB_DISABLE_XET='1'
$env:PATH="$PSScriptRoot\tools\bin;$PSScriptRoot\.venv\Lib\site-packages\torch\lib;$env:PATH"
$python=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
function Invoke-LocalPython { & $python -B @args; if ($LASTEXITCODE) {throw "Python exited with $LASTEXITCODE"} }
