param([string[]]$Stages,[string]$Source,[switch]$Full)
. .\local.ps1
$env:HF_HUB_OFFLINE='1'
if ($Stages) { Invoke-LocalPython src/component_bench.py ($Stages -join ',') }
else {
    $extra=@()
    if ($Source) { $extra += @('--source',$Source) }
    if ($Full) { $extra += '--full' }
    Invoke-LocalPython src/main.py benchmark @extra
}
