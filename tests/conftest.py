"""テスト共通設定。

テストにはオープンライセンスの日本語フォントが 1 つ必要。次の順に探す:
  1. 環境変数 KUSEFONT_TEST_FONT
  2. リポジトリの fonts/ 以下の OFL フォント
  3. OS にある Noto Sans CJK / Noto Sans JP
見つからなければ該当テストは skip される。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from kusefont.fonts import discover_fonts, list_faces

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    r"C:\Windows\Fonts\NotoSansJP-VF.ttf",
    str(Path.home() / "AppData/Local/Microsoft/Windows/Fonts/NotoSansJP-Regular.ttf"),
]


def _find_font():
    env = os.environ.get("KUSEFONT_TEST_FONT")
    if env and Path(env).exists():
        return list_faces(env)[0]
    faces = [f for f in discover_fonts([ROOT / "fonts"]) if "jp" in f.family.lower() or "gothic" in f.family.lower()]
    if faces:
        # get_fonts.ps1 で候補一式を取ると、名前順の先頭は BIZ UDゴシック Bold になる。
        # テストの閾値は Noto Sans JP Regular 前提なので、それを優先し、次に Regular を選ぶ。
        def rank(f):
            return (f.family != "Noto Sans JP", f.style != "Regular")
        return min(faces, key=rank)
    for c in CANDIDATES:
        if Path(c).exists():
            return list_faces(c)[0]
    return None


@pytest.fixture(scope="session")
def jp_face():
    face = _find_font()
    if face is None:
        pytest.skip("テスト用の日本語オープンフォントが見つかりません（fonts/ に Noto Sans JP を置いてください）")
    return face
