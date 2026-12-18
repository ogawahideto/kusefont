# ベースフォント候補（SIL OFL）を fonts\ にダウンロードする
# 失敗したフォントは https://fonts.google.com から手動で取得して fonts\ に置く
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force -Path fonts | Out-Null

$base = "https://github.com/google/fonts/raw/main/ofl"
$fonts = @{
    "NotoSansJP-VF.ttf"           = "$base/notosansjp/NotoSansJP%5Bwght%5D.ttf"
    "ZenMaruGothic-Regular.ttf"   = "$base/zenmarugothic/ZenMaruGothic-Regular.ttf"
    "BIZUDGothic-Regular.ttf"     = "$base/bizudgothic/BIZUDGothic-Regular.ttf"
    "KleeOne-Regular.ttf"         = "$base/kleeone/KleeOne-Regular.ttf"
    "Yomogi-Regular.ttf"          = "$base/yomogi/Yomogi-Regular.ttf"
}
foreach ($name in $fonts.Keys) {
    $dst = Join-Path "fonts" $name
    if (Test-Path $dst) { Write-Host "スキップ（取得済み）: $name"; continue }
    try {
        Invoke-WebRequest -Uri $fonts[$name] -OutFile $dst -UseBasicParsing
        Write-Host "取得: $name"
    } catch {
        Write-Warning "取得失敗: $name （$($fonts[$name])）"
    }
}

# 手書き風フォント（手本・ベンチマーク用。samples\handwriting に置く）
# kusefont bench samples\handwriting\*.ttf --base fonts\NotoSansJP-VF.ttf で精度を測れる
New-Item -ItemType Directory -Force -Path samples\handwriting | Out-Null
$hw = @{
    "KleeOne-Regular.ttf"       = "https://github.com/fontworks-fonts/Klee/raw/master/fonts/ttf/KleeOne-Regular.ttf"
    "Yomogi-Regular.ttf"        = "https://github.com/satsuyako/YomogiFont/raw/ver3.00/fonts/ttf/Yomogi-Regular.ttf"
    "HachiMaruPop-Regular.ttf"  = "https://github.com/noriokanisawa/HachiMaruPop/raw/master/fonts/ttf/HachiMaruPop-Regular.ttf"
    "ZenKurenaido-Regular.ttf"  = "https://github.com/googlefonts/zen-kurenaido/raw/main/fonts/ttf/ZenKurenaido-Regular.ttf"
}
foreach ($name in $hw.Keys) {
    $dst = Join-Path "samples\handwriting" $name
    if (Test-Path $dst) { Write-Host "スキップ（取得済み）: $name"; continue }
    try {
        Invoke-WebRequest -Uri $hw[$name] -OutFile $dst -UseBasicParsing
        Write-Host "取得: $name"
    } catch {
        Write-Warning "取得失敗: $name （$($hw[$name])）"
    }
}
