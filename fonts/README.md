# fonts/

ベースフォント候補を置くフォルダです（中身は Git 管理外）。

`scripts\get_fonts.ps1` を実行すると、性格の違う OFL フォントを一式取得します。
アプリは書き手のサンプルに合わせて、この中から自動でベースを選びます（「3. ベース選び・解析」→「近いフォントを探す」）。

| 系統 | フォント | 備考 |
|---|---|---|
| ゴシック | Noto Sans JP | 可変フォント。Thin〜Black の各ウェイトを別候補として扱う |
| ゴシック | Zen Kaku Gothic New | Light / Regular / Medium / Bold。手書き風の手本で選ばれることが多かった |
| ゴシック | BIZ UDゴシック | Regular / Bold |
| 丸ゴシック | Zen Maru Gothic | Light / Regular / Medium / Bold |
| 丸ゴシック | 小杉丸ゴシック | Regular |
| 明朝 | Noto Serif JP | 可変フォント |
| 明朝 | BIZ UD明朝 | Regular / Bold |
| 明朝 | しっぽり明朝 | Regular〜Bold |
| 教科書体 | Klee One | Regular / SemiBold |

すべて JIS 第 1 水準の漢字を 100% 収録しています。

**置けるのは改変・再配布が許可されたフォント（SIL OFL など）だけです。**
アプリはフォント内のライセンス表記か、同じフォルダの OFL.txt / LICENSE で判定し、判定できないものは候補から外します。
自分で追加するときも、ライセンス文をフォントと同じフォルダに置いてください。

手書き風フォント（よもぎ・はちまるポップ等）は `samples\handwriting\` に置きます。
ここ（fonts\）に置くと、ベンチマークで手本と同じフォントをベースに選んでしまうためです。
