param([switch]$CommunityOnly)
. .\local.ps1
if ($CommunityOnly) { Invoke-LocalPython src/assets.py community; return }
if (-not (Test-Path -LiteralPath $python)) { python -I -B -m venv .venv; if ($LASTEXITCODE) { throw 'Python 3.12 x64 is required.' } }
Invoke-LocalPython -c "import sys; assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32"
Invoke-LocalPython -m pip install -r requirements.txt
Invoke-LocalPython -m pip check
Invoke-LocalPython src/assets.py
$env:HF_HUB_OFFLINE='1'
Invoke-LocalPython src/verify.py
Invoke-LocalPython -m unittest discover -s tests -v
