"""文字セットやテンプレートのレイアウト定数。

ここを変えるとテンプレートの読み取り位置も変わるため、
変更したら必ず tests/ を実行すること（合成スキャンで往復テストしている）。
"""

from __future__ import annotations

# --- テンプレートに書いてもらう文字 -------------------------------------------
HIRAGANA_BASIC = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねの"
    "はひふへほまみむめもやゆよらりるれろわをん"
)
LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LATIN_LOWER = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"

# 漢字は「どの癖を測るためか」で選んでいる。画数が少なく、その要素がはっきり出る字を優先した。
KANJI_PROBE = (
    "一二三十土王日月木本東京国"  # 横画の右上がり・字面のバランス
    "永"                          # 永字八法：とめ・はね・はらい・点・折れがすべて入る
    "人入大八文父"                # はらい（左はらい・右はらい）
    "小水手子了心寸"              # はね（縦画のはね・そりのはね）・点
    "止正"                        # とめ
    "口田回己力九刀"              # 角・折れ（角の丸み、折れの形）
)
# カタカナは直線と角が多く、ひらがなとは癖の出方が違うので一部を書いてもらう。
# 角（コロヨ）、はらい（ノスク）、はね（レル）を含む字を選んだ。
KATAKANA_PROBE = "アイウカキクコサシスセタトノフマムヨルレロン"

TEMPLATE_CHARS = HIRAGANA_BASIC + KATAKANA_PROBE + KANJI_PROBE + LATIN_UPPER + LATIN_LOWER + DIGITS


# --- 書き出し対象の文字セット ---------------------------------------------------
def _range(a: int, b: int) -> str:
    return "".join(chr(c) for c in range(a, b + 1))


CHARSETS: dict[str, str] = {
    # ASCII 印字可能文字
    "latin": _range(0x20, 0x7E),
    # ひらがな・カタカナ・全角記号の主要部分
    "kana": _range(0x3041, 0x3096) + _range(0x30A1, 0x30FA) + "ー・、。「」『』（）！？　",
}
CHARSETS["basic"] = CHARSETS["latin"] + CHARSETS["kana"] + KANJI_PROBE


# --- テンプレートの物理レイアウト（A4 縦） -----------------------------------------
DPI = 300
PAGE_W_MM, PAGE_H_MM = 210.0, 297.0
MARGIN_MM = 12.0
MARKER_MM = 14.0           # ArUco マーカー一辺
GRID_COLS = 9
CELL_MM = 19.0             # セル（ラベル＋記入枠）の幅
LABEL_MM = 5.0             # 記入枠の上のラベル帯の高さ
BOX_MM = 16.0              # 記入枠（正方形）
GRID_TOP_MM = MARGIN_MM + MARKER_MM + 4.0
GRID_ROWS = 10             # 1 ページあたりの行数

# 記入枠を em 正方形とみなしたときのベースライン位置（上からの比率）
# Noto CJK 等の typoAscender 880 / UPM 1000 に合わせている
BASELINE_RATIO = 0.88

# ArUco: 1 ページにつき 4 個。ページ p は id 4p..4p+3（左上・右上・右下・左下）
ARUCO_DICT = "DICT_4X4_50"
MAX_PAGES = 12

# 解析時に記入枠を正規化するピクセルサイズ
GLYPH_PX = 192
# 記入枠の内側をこの比率だけ削って枠線の残りを除去する
BOX_INSET_RATIO = 0.04
# インク比率がこれ未満なら未記入とみなす
MIN_INK_RATIO = 0.004


def mm_to_px(mm: float, dpi: int = DPI) -> int:
    return int(round(mm / 25.4 * dpi))
