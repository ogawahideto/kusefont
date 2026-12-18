# PyInstaller で dist\KuseFont\KuseFont.exe を作る（フォルダ形式。起動が速い）
# 注意: Linux 上で作成した雛形のため未検証。import エラーが出たら --collect-submodules を足す
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
$venvPy = ".\.venv\Scripts\python.exe"

& $venvPy -m PyInstaller `
    --noconfirm --clean --windowed `
    --name KuseFont `
    --paths src `
    --collect-submodules skimage.morphology `
    --collect-submodules skimage.feature `
    --collect-data skimage `
    packaging\kusefont_app.py

# ベースフォント候補を exe の隣に同梱（OFL なので再配布可）
if (Test-Path fonts) {
    New-Item -ItemType Directory -Force -Path dist\KuseFont\fonts | Out-Null
    Copy-Item fonts\*.ttf, fonts\*.otf dist\KuseFont\fonts\ -ErrorAction SilentlyContinue
}
Write-Host "完了: dist\KuseFont\KuseFont.exe"
