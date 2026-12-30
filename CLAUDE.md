# CLAUDE.md — KuseFont 開発ガイド（Claude Code 向け）

このファイルは Claude Code が最初に読む前提で書いています。人間の開発者も同じ内容で作業できます。

## プロジェクト概要

手書き文字をスキャンして「癖」（傾き・右上がり・太さ・字面の大きさ・位置ずれ・揺らぎ）を数値化し、
それを既存のオープンフォント（OFL）のアウトラインに適用して新しいフォントを作る Windows デスクトップアプリ。

**設計方針：静的解析が主、AI は補助。**
- 癖の数値化とフォント変形は OpenCV / scikit-image / fontTools / skia-pathops による決定的な処理
- AI（ONNX）は「雰囲気の近さ」の評価や、将来の未記入字生成などに限定し、出力は必ず静的特徴量で検証する
- AI が無くても全機能が動くこと（ONNX モデルが無ければ HOG にフォールバック）

詳細は `docs/ARCHITECTURE.md`、今後の作業は `docs/ROADMAP.md`。

## 開発環境（Windows）

```powershell
# 初回のみ（.venv 作成 + 依存インストール）
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# OFL フォントのダウンロード（任意。手動で fonts\ に置いても良い）
powershell -ExecutionPolicy Bypass -File scripts\get_fonts.ps1

.\.venv\Scripts\Activate.ps1
python -m kusefont            # GUI 起動
python -m pytest              # テスト
kusefont demo --font fonts\NotoSansJP\NotoSansJP[wght].ttf --out out\demo --realistic   # 紙なしで全工程を試す
```

Python は 3.11〜3.13（推奨 3.12）。

## 作業ルール

- **変更したら `python -m pytest` を必ず通す。** 合成スキャン（`simulate.py`）で「既知の癖を与えて、解析で復元できるか」を往復テストしている。アルゴリズムを変えたらまずこれを確認する。
- `FakeHand.realistic()` は字ごとのばらつき・線のうねり（elastic distortion）・筆圧による線幅変化・インクのムラを加えたプリセット。精度に関わる変更はこの条件でも確認する。
  現状の精度（4 条件 × 3 シード）: 傾き ±1.6°、右上がり ±1.4°、横幅・大きさ ±2.3% 以内。
- **手書き風フォントでのベンチマーク**：`kusefont bench samples\handwriting\*.ttf --base fonts\NotoSansJP\NotoSansJP[wght].ttf`
  手書き風の OFL フォント（Klee One・よもぎ・はちまるポップ・Zen Kurenaido、`get_fonts.ps1` で取得）を正解にして、
  癖の転写で手本にどれだけ近づくか（形状距離・重なり率）を測る。変形の改善はこの数値で評価する。
  現状（記入シート 166 字・Noto Sans JP ベース、2026-12-28 に Windows で計測）: 重なり率の平均改善 +0.191、英数字の余白誤差 0.043 → 0.020 em、全角の余白誤差 0.056 → 0.033 em、角の誤差 2.3 → 1.75。`tests` にも退行チェックがある（samples/handwriting があるときだけ実行）。
- **とめ・はね・はらいの検出を変えたら** `kusefont strokes samples\handwriting\KleeOne-Regular.ttf --out out\strokes.png` で
  色分けシートを出し、目で確認する（はねのある字：永小水手子心力九刀己）。数値だけでは誤りに気づきにくい。
- 紙に書かなくても検証できるよう、新しい特徴量を足すときは `simulate.FakeHand` にも対応するパラメータを足し、往復テストを書く。
- GUI の重い処理は `MainWindow.run_bg()` 経由で別スレッドに逃がす。GUI スレッドで解析・フォント生成をしない。
  **QThread は使わない**（OpenCV / Pillow / skimage を QThread 上で動かすとウィンドウ表示中にセグフォルトした）。
  run_bg は threading.Thread で実行し、結果と進捗を Qt のシグナルで返す。
- コードのコメント・UI 文言・ドキュメントは日本語（自然な現代日本語）。識別子は英語。

## Windows 特有の落とし穴（必ず守る）

1. **画像の読み書きは `io_utils.imread / imwrite` を使う。** `cv2.imread` / `cv2.imwrite` は日本語を含むパスで失敗する。
2. **テキストファイルは `encoding="utf-8"` を明示する。** 既定は cp932 になる。JSON は `io_utils.read_json / write_json`。
3. **`opencv-python` ではなく `opencv-python-headless` を使う。** 前者は独自の Qt プラグインを同梱していて PySide6 と衝突する。依存を足すときに通常版が混ざらないよう注意。
4. コンソール出力は `cli.main()` で UTF-8 に再設定済み。`print` で文字化けしたら `$env:PYTHONUTF8=1` を確認。
5. パスは `pathlib.Path` で扱い、`/` 連結や `os.sep` 前提のコードを書かない。
6. ユーザーデータは `io_utils.app_data_dir()`（`%LOCALAPPDATA%\KuseFont`）に置く。Program Files 以下には書き込まない。
7. フォントのインストールは `winfont.install_user_font`（ユーザー単位・管理者権限不要）。

## ベースフォント

- ベースは固定しない。`fonts\` の候補（`scripts\get_fonts.ps1` で取得）から、書き手のサンプルに合わせて自動で選ぶ
  （`matching.choose_base`：全候補に実際に癖を適用して比べる）。Noto は候補の 1 つにすぎない。
- 精度を測るときは `kusefont bench samples\handwriting\*.ttf --pool fonts`（自動選定）と `--base <font>`（固定）を使い分ける。
- 可変フォントは名前付きインスタンスごとに別候補（`FontFace.variation`）。フォントを開くときは `fonts.open_face` を使う
  （`open_font` は可変フォントのインスタンスを考慮しない）。
- フォントファイルは常にメモリに読み込んで開く（`fonts._read`）。ファイルを開いたままキャッシュすると Windows で削除・差し替えできなくなる。

## フォントのライセンス（重要）

- ベースにできるのは改変・再配布が許可されたフォントのみ。`fonts.discover_fonts` は既定で OFL / Apache 等と判定できたものだけを候補にする。
- OFL の Reserved Font Name 対策として、出力フォントの名前にベースフォントのファミリー名を含めることを `builder._check_family_name` で禁止している。外さないこと。
- 出力フォントの name テーブルには、ベースのライセンス文（ID 13/14）と改変元を記録している。
- Windows 標準フォント（游ゴシック・メイリオ等）は記入シートのラベル描画にだけ使い、ベースにはしない。

## モジュール早見表

| ファイル | 役割 |
|---|---|
| `config.py` | 文字セット・テンプレートの寸法。変えたらテスト必須 |
| `template.py` | 記入シート生成と記入枠の座標計算（スキャン側も同じ関数を使う） |
| `scan.py` | ArUco 検出 → 台形補正 → 記入枠切り出し → 二値化 |
| `features.py` | 字形画像からの特徴量（傾き・右上がり・線幅・ギザつき等） |
| `style.py` | 参照フォントとの差分から `StyleParams` を推定（全体・字種別・文字別の 3 段階） |
| `scripts.py` | 字種の分類（ひらがな・漢字・英字など） |
| `strokes.py` | とめ・はね・はらいの検出（骨格の端点を分類）と色分け表示。`kusefont strokes` で確認シートを出せる |
| `standard.py` | 日本の標準的な書き方（ひらがな・カタカナ・数字の筆順・画の種類・書く向き）。縦画・横画のない字の傾き・右上がりを測らない判定と、離れた画（ン・シ・ツ・ハなど）の向きを手本に合わせて回す処理。ン/ソ・シ/ツは画ごとの向きの範囲で取り違えを防ぐ |
| `hitsujun.py` | ひらがな・カタカナ・数字の筆順の手本（画ごとの点列）と照合。fude（MIT）から取り込み。スマホ・液タブの終筆判定の補正（`phone.apply_standard`）に使う |
| `transform.py` | `StyleParams` をアウトラインに適用（オフセット→アフィン→揺らぎ） |
| `warp.py` | 書いた字の中の形（角・曲がり・画の配置）を手書きに寄せる非剛体変形。骨格から同じ線幅で描き直して比べ、オプティカルフローの変位場で輪郭点を動かす |
| `parts.py` | 漢字を偏・旁・冠・脚に分け（ベースの字形のすき間から推定）、書いた漢字の部品のずれを、同じ形の部品を持つ書いていない漢字に移す |
| `boxes.py` | 四角（口・日など）を台形に書く癖。中が空の四角（口）は内側の白い部分の形で、中に画のある四角（日・田）は外枠で測り、ベースの漢字の囲まれた部分だけを台形にする |
| `builder.py` | 変形後のグリフから TTF を組み立てる |
| `matching.py` | ベースフォントの自動選定（静的特徴で並べる → 全候補に癖を適用して比べる） |
| `ai/embedding.py` | 形状埋め込み（ONNX があれば NN、なければ HOG） |
| `simulate.py` | テスト・デモ用の合成スキャン |
| `evaluate.py` | 手書き風フォントを正解にしたベンチマーク |
| `pipeline.py` | GUI/CLI 共通の処理フローとプロジェクト保存 |
| `gui/app.py` | PySide6 GUI |
| `web/phone.html` | スマホ（指・ペン）で1字ずつ書く記入ページ。`web/phone_template.html` を `scripts/make_phone_page.py` で文字セット込みに生成。書き出す JSON は `scan.load_phone_json` / `Project.import_scans` が読む（スキャンと同じ形式の二値画像＋ストローク座標） |
| `winfont.py` | Windows へのフォントインストール |

## exe 化

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_exe.ps1
```

`dist\KuseFont\KuseFont.exe` ができる。インストーラーは `packaging\kusefont.iss` を Inno Setup で開いてビルド。
**注意：exe 化は Linux 上で作った雛形のため Windows では未検証。** 起動時に scikit-image 関連の import エラーが出たら、
`build_exe.ps1` の PyInstaller 引数に `--collect-submodules skimage.morphology --collect-submodules skimage.feature` などを足す。
