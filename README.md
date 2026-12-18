# KuseFont

自分の手書き文字を解析して、その「癖」を既存のオープンフォントに適用し、オリジナルフォントを作る Windows アプリです。

日本語フォントは数千字以上あるため、全部を手書きするのは大変です。KuseFont は 166 字だけ書いてもらい、
そこから傾き・右上がり・太さ・字面のバランス・字間・角の丸みなどの癖を数値化して、ベースフォントの全グリフに転写します。

## 使い方

1. **記入シートを書き出す** — A4 の PDF を印刷して、各マスに普段どおりの字で書く
2. **取り込み** — スキャンまたはスマホで撮影した画像を読み込む（四隅のマーカーで自動補正）
3. **ベース選び・解析** — 手書きに近いオープンフォントを提案。選んだフォントとの差分から癖を推定
4. **調整・書き出し** — スライダーで癖の強さを調整し、プレビューを確認して TTF を書き出す / PC にインストール

## セットアップ（開発者向け）

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\get_fonts.ps1   # OFL フォントを fonts\ に取得
powershell -ExecutionPolicy Bypass -File scripts\run.ps1         # GUI 起動
```

紙に書かずに動作を試すなら:

```powershell
.\.venv\Scripts\Activate.ps1
kusefont demo --font fonts\NotoSansJP-VF.ttf --out out\demo
```

## 仕組み（概要）

| 工程 | 手法 |
|---|---|
| 台形補正 | ArUco マーカー + ホモグラフィ（静的） |
| 癖の数値化 | シアー探索による傾き推定、Hough 変換による横画角度、距離変換による線幅 など（静的） |
| ベースフォント選び | 静的特徴量の距離 + 形状埋め込みの類似度（ONNX モデルがあれば AI、無ければ HOG） |
| フォント変形 | アウトラインのオフセット・アフィン変形・揺らぎ（fontTools / skia-pathops、静的） |

詳しくは [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、今後の予定は [docs/ROADMAP.md](docs/ROADMAP.md)。

## ライセンスについて

- 生成されるフォントはベースフォントの派生物です。ベースフォントのライセンス（多くは SIL OFL 1.1）に従います。
- OFL の規定により、出力フォントにはベースフォントと異なる名前を付ける必要があります（アプリ側で強制しています）。
- 本アプリのソースコードは MIT ライセンスです。
