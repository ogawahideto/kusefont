# 開発環境のセットアップ: .venv を作り、依存をインストールする
# 使い方: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-WithAI]
param([switch]$WithAI)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"

# Python 3.12 → 3.13 → 3.11 の順で探す（py ランチャー優先）
$py = $null
foreach ($v in @("3.12", "3.13", "3.11")) {
    try { & py "-$v" -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-$v"); break } } catch {}
}
if (-not $py) {
    if (Get-Command python -ErrorAction SilentlyContinue) { $py = @("python") }
    else { throw "Python 3.11〜3.13 が見つかりません。https://www.python.org/ からインストールしてください。" }
}
Write-Host "使用する Python: $($py -join ' ')"

$pyExe = $py[0]
$pyArgs = @($py | Select-Object -Skip 1)
if (-not (Test-Path .venv)) { & $pyExe @pyArgs -m venv .venv }
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip
$extras = "dev"
if ($WithAI) { $extras = "dev,ai" }
& $venvPy -m pip install -e ".[$extras]"

Write-Host ""
Write-Host "完了しました。"
Write-Host "  有効化:   .\.venv\Scripts\Activate.ps1"
Write-Host "  フォント: powershell -ExecutionPolicy Bypass -File scripts\get_fonts.ps1"
Write-Host "  テスト:   python -m pytest"
Write-Host "  起動:     python -m kusefont"
