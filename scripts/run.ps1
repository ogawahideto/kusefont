# GUI を起動する
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
& .\.venv\Scripts\python.exe -m kusefont @args
