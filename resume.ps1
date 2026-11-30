. .\local.ps1
$env:HF_HUB_OFFLINE='1'
Invoke-LocalPython src/main.py resume
