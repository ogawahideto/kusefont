"""フォントファイルの列挙・ライセンス判定・ラスタライズ。"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

from . import config

FONT_EXTS = {".ttf", ".otf", ".ttc", ".otc"}


@dataclass(frozen=True)
class FontFace:
    """フォントファイル内の 1 フェイス（TTC なら index で区別）。"""

    path: str
    index: int
    family: str
    style: str
    license_ok: bool  # SIL OFL など改変・再配布可能なライセンスか

    @property
    def label(self) -> str:
        return f"{self.family} {self.style}".strip()

    def to_dict(self) -> dict:
        return {"path": self.path, "index": self.index, "family": self.family,
                "style": self.style, "license_ok": self.license_ok}


OPEN_LICENSE_MARKERS = ("open font license", "scripts.sil.org/ofl", "openfontlicense.org",
                        "apache license", "ubuntu font licence")


def _is_open_license(font: TTFont) -> bool:
    name = font["name"]
    text = " ".join(filter(None, [name.getDebugName(13), name.getDebugName(14)])).lower()
    return any(m in text for m in OPEN_LICENSE_MARKERS)


def open_font(path: str | Path, index: int = 0) -> TTFont:
    path = Path(path)
    if path.suffix.lower() in {".ttc", ".otc"}:
        return TTFont(str(path), fontNumber=index, lazy=True)
    return TTFont(str(path), lazy=True)


def list_faces(path: str | Path) -> list[FontFace]:
    path = Path(path)
    faces: list[FontFace] = []
    try:
        if path.suffix.lower() in {".ttc", ".otc"}:
            fonts = TTCollection(str(path), lazy=True).fonts
        else:
            fonts = [TTFont(str(path), lazy=True)]
    except Exception:
        return faces
    for i, f in enumerate(fonts):
        n = f["name"]
        faces.append(FontFace(str(path), i, n.getDebugName(1) or path.stem,
                              n.getDebugName(2) or "", _is_open_license(f)))
    return faces


def discover_fonts(dirs: list[str | Path], only_open: bool = True,
                   family_filter: str | None = None) -> list[FontFace]:
    """フォルダ以下のフォントを列挙する。既定では OFL 等のオープンライセンスのみ。"""
    out: list[FontFace] = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in FONT_EXTS:
                for face in list_faces(p):
                    if only_open and not face.license_ok:
                        continue
                    if family_filter and family_filter.lower() not in face.family.lower():
                        continue
                    out.append(face)
    return out


def system_label_font_path() -> str | None:
    """テンプレートのラベル描画用フォント（配布しないので OS 標準で良い）。"""
    candidates = []
    if sys.platform == "win32":
        candidates += [r"C:\Windows\Fonts\YuGothM.ttc", r"C:\Windows\Fonts\meiryo.ttc",
                       r"C:\Windows\Fonts\msgothic.ttc"]
    candidates += ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                   "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


@lru_cache(maxsize=64)
def _pil_font(path: str, index: int, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size, index=index)


def has_glyph(face: FontFace, ch: str) -> bool:
    return ord(ch) in _cmap(face.path, face.index)


@lru_cache(maxsize=32)
def _cmap(path: str, index: int) -> frozenset[int]:
    return frozenset(open_font(path, index).getBestCmap().keys())


def render_glyph(face: FontFace, ch: str, px: int = config.GLYPH_PX) -> np.ndarray:
    """記入枠と同じ座標系（枠 = em 正方形、ベースライン = BASELINE_RATIO）で描画する。

    戻り値はインク=255 / 背景=0 の uint8 画像。
    """
    font = _pil_font(face.path, face.index, px)
    img = Image.new("L", (px, px), 0)
    draw = ImageDraw.Draw(img)
    draw.text((px / 2, px * config.BASELINE_RATIO), ch, fill=255, font=font, anchor="ms")
    # アンチエイリアスの縁を残すと線幅が太く測られるので、スキャン側と同じく二値化する
    return np.where(np.asarray(img) >= 128, 255, 0).astype(np.uint8)


@lru_cache(maxsize=4096)
def glyph_metrics(face: FontFace, ch: str) -> tuple[float, float]:
    """(送り幅, 字面の幅) を em 比で返す。字面が空（スペース等）なら幅 0。"""
    from fontTools.pens.boundsPen import BoundsPen

    f = _ttfont(face.path, face.index)
    name = f.getBestCmap()[ord(ch)]
    upm = f["head"].unitsPerEm
    gs = f.getGlyphSet()
    bp = BoundsPen(gs)
    gs[name].draw(bp)
    ink = 0.0 if bp.bounds is None else (bp.bounds[2] - bp.bounds[0]) / upm
    return f["hmtx"][name][0] / upm, ink


@lru_cache(maxsize=16)
def _ttfont(path: str, index: int) -> TTFont:
    return open_font(path, index)
