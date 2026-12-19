# ベースフォント候補（すべて SIL OFL）と、手本・ベンチマーク用の手書き風フォントを取得する。
# 使い方: powershell -ExecutionPolicy Bypass -File scripts\get_fonts.ps1
#
# 候補は「書き手のサンプルに合わせて自動で選ぶ」ための母集団なので、性格の違う系統を揃えている。
#   ゴシック: Noto Sans JP（可変・全ウェイト）, Zen Kaku Gothic New, BIZ UDゴシック
#   丸ゴシック: Zen Maru Gothic, 小杉丸ゴシック
#   明朝: Noto Serif JP（可変）, BIZ UD明朝, しっぽり明朝
#   教科書体: Klee One
# いずれも JIS 第 1 水準の漢字を 100% 収録していることを確認済み。
# 各フォントのフォルダにライセンス文（OFL.txt）も保存する（アプリはこれでもライセンスを判定する）。
# 失敗したものは https://fonts.google.com などから手動で取得して fonts\<名前>\ に置けばよい。
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Get-FontSet($dir, $baseUrl, $files, $license) {
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($f in $files + @($license)) {
        if (-not $f) { continue }
        $name = Split-Path $f -Leaf
        if ($name -match '^(LICENSE|OFL)') { $name = "OFL.txt" }
        $name = $name -replace '%5B', '[' -replace '%5D', ']'
        $dst = Join-Path $dir $name
        # 可変フォントの名前（NotoSansJP[wght].ttf）の [ ] はワイルドカード扱いになるので、
        # 一時ファイルに保存してから -LiteralPath で移す。
        if (Test-Path -LiteralPath $dst) { continue }
        $tmp = Join-Path $dir ("_download_" + [guid]::NewGuid().ToString("N") + ".tmp")
        try {
            Invoke-WebRequest -Uri "$baseUrl/$f" -OutFile $tmp -UseBasicParsing
            Move-Item -LiteralPath $tmp -Destination $dst
            Write-Host "取得: $dir\$name"
        } catch {
            Write-Warning "取得失敗: $baseUrl/$f"
            if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force }
        }
    }
}

$gf = "https://github.com/google/fonts/raw/main/ofl"
$gh = "https://github.com"

# --- ベースフォント候補（fonts\） -------------------------------------------------
Get-FontSet "fonts\NotoSansJP"  "$gf/notosansjp"  @("NotoSansJP%5Bwght%5D.ttf")  "OFL.txt"
Get-FontSet "fonts\NotoSerifJP" "$gf/notoserifjp" @("NotoSerifJP%5Bwght%5D.ttf") "OFL.txt"
Get-FontSet "fonts\ZenKakuGothicNew" "$gh/googlefonts/zen-kakugothic/raw/main" `
    @("fonts/ttf/ZenKakuGothicNew-Light.ttf", "fonts/ttf/ZenKakuGothicNew-Regular.ttf",
      "fonts/ttf/ZenKakuGothicNew-Medium.ttf", "fonts/ttf/ZenKakuGothicNew-Bold.ttf") "OFL.txt"
Get-FontSet "fonts\ZenMaruGothic" "$gh/googlefonts/zen-marugothic/raw/main" `
    @("fonts/ttf/ZenMaruGothic-Light.ttf", "fonts/ttf/ZenMaruGothic-Regular.ttf",
      "fonts/ttf/ZenMaruGothic-Medium.ttf", "fonts/ttf/ZenMaruGothic-Bold.ttf") "OFL.txt"
Get-FontSet "fonts\BIZUDGothic" "$gh/googlefonts/morisawa-biz-ud-gothic/raw/main" `
    @("fonts/ttf/BIZUDGothic-Regular.ttf", "fonts/ttf/BIZUDGothic-Bold.ttf") "OFL.txt"
Get-FontSet "fonts\BIZUDMincho" "$gh/googlefonts/morisawa-biz-ud-mincho/raw/main" `
    @("fonts/ttf/BIZUDMincho-Regular.ttf", "fonts/ttf/BIZUDMincho-Bold.ttf") "OFL.txt"
Get-FontSet "fonts\KosugiMaru" "$gh/googlefonts/kosugi-maru/raw/main" `
    @("fonts/ttf/KosugiMaru-Regular.ttf") "LICENSE.txt"
Get-FontSet "fonts\ShipporiMincho" "$gh/fontdasu/ShipporiMincho/raw/master" `
    @("fonts/ttf/ShipporiMincho-Regular.ttf", "fonts/ttf/ShipporiMincho-Medium.ttf",
      "fonts/ttf/ShipporiMincho-SemiBold.ttf", "fonts/ttf/ShipporiMincho-Bold.ttf") "OFL.txt"
Get-FontSet "fonts\KleeOne" "$gh/fontworks-fonts/Klee/raw/master" `
    @("fonts/ttf/KleeOne-Regular.ttf", "fonts/ttf/KleeOne-SemiBold.ttf") "OFL.txt"

# --- 手書き風フォント（samples\handwriting\。手本・ベンチマーク用） -------------------------
# kusefont bench samples\handwriting\*.ttf --base fonts\NotoSansJP\NotoSansJP[wght].ttf で精度を測れる。
# ベース候補（fonts\）とは分けておく。同じフォントが両方にあると、自分自身をベースに選んでしまうため。
New-Item -ItemType Directory -Force -Path samples\handwriting | Out-Null
Get-FontSet "samples\handwriting" "$gh/fontworks-fonts/Klee/raw/master" @("fonts/ttf/KleeOne-Regular.ttf") $null
Get-FontSet "samples\handwriting" "$gh/satsuyako/YomogiFont/raw/ver3.00" @("fonts/ttf/Yomogi-Regular.ttf") $null
Get-FontSet "samples\handwriting" "$gh/noriokanisawa/HachiMaruPop/raw/master" @("fonts/ttf/HachiMaruPop-Regular.ttf") $null
Get-FontSet "samples\handwriting" "$gh/googlefonts/zen-kurenaido/raw/main" @("fonts/ttf/ZenKurenaido-Regular.ttf") "OFL.txt"
