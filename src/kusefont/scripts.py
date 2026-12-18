"""文字の字種分類。

記入シートに無い字種（カタカナ等）は、形の近い字種の推定値を借りて適用する
（template_script）。分類を変えたら style.py の字種別推定と bench の数値を確認すること。
"""

from __future__ import annotations

HIRAGANA = "hiragana"
KATAKANA = "katakana"
KANJI = "kanji"
LATIN_UPPER = "latin_upper"
LATIN_LOWER = "latin_lower"
DIGIT = "digit"
OTHER = "other"

SCRIPT_LABELS = {
    HIRAGANA: "ひらがな", KATAKANA: "カタカナ", KANJI: "漢字",
    LATIN_UPPER: "英大文字", LATIN_LOWER: "英小文字", DIGIT: "数字", OTHER: "その他",
}


def script_of(ch: str) -> str:
    c = ord(ch)
    if 0x3041 <= c <= 0x309F:
        return HIRAGANA
    if 0x30A0 <= c <= 0x30FF or 0x31F0 <= c <= 0x31FF or 0xFF66 <= c <= 0xFF9F:
        return KATAKANA
    if 0x4E00 <= c <= 0x9FFF or 0x3400 <= c <= 0x4DBF or 0xF900 <= c <= 0xFAFF or c == 0x3005:
        return KANJI
    if "A" <= ch <= "Z" or 0xFF21 <= c <= 0xFF3A:
        return LATIN_UPPER
    if "a" <= ch <= "z" or 0xFF41 <= c <= 0xFF5A:
        return LATIN_LOWER
    if "0" <= ch <= "9" or 0xFF10 <= c <= 0xFF19:
        return DIGIT
    return OTHER


# 記入シートに無い字種 → 推定値を借りる字種
_BORROW = {KATAKANA: HIRAGANA}


def template_script(ch: str) -> str:
    """推定値を引くときの字種（記入シートに無い字種は近い字種に読み替える）。"""
    s = script_of(ch)
    return _BORROW.get(s, s)
