param([switch]$ExportOnly,[switch]$PreviewMatching,[switch]$Finalize,[string[]]$Files)
. .\local.ps1
$env:HF_HUB_OFFLINE='1'
$mode=if ($PreviewMatching) {'preview'} elseif ($Finalize) {'finalize'} elseif ($ExportOnly) {'export'} else {'run'}
if ($Files) { Invoke-LocalPython src/main.py $mode --files @Files }
else { Invoke-LocalPython src/main.py $mode }
