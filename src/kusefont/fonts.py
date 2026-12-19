"""フォントファイルの列挙・ライセンス判定・ラスタライズ。"""

from __future__ import annotations

import io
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
    """フォントファイル内の 1 フェイス。

    TTC なら index で、可変フォントなら名前付きインスタンス（variation, 例 "Light"）で区別する。
    可変フォントは Noto Sans JP など最近の OFL フォントに多く、1 ファイルに全ウェイトが入っている。
    ウェイトごとに別の候補として扱うと、書き手の線の太さに近いウェイトをベースに選べる。
    """

    path: str
    index: int
    family: str
    style: str
    license_ok: bool  # SIL OFL など改変・再配布可能なライセンスか
    variation: str = ""  # 可変フォントの名前付きインスタンス名。静的フォントは空

    @property
    def label(self) -> str:
        return f"{self.family} {self.style}".strip()

    def to_dict(self) -> dict:
        return {"path": self.path, "index": self.index, "family": self.family,
                "style": self.style, "license_ok": self.license_ok, "variation": self.variation}


OPEN_LICENSE_MARKERS = ("open font license", "scripts.sil.org/ofl", "openfontlicense.org",
                        "apache license", "ubuntu font licence")


def _is_open_license(font: TTFont, path: Path | None = None) -> bool:
    """フォント内のライセンス表記（name ID 13/14）、なければ同じフォルダか
    2 つ上までのフォルダにある OFL.txt / LICENSE で判定する（はちまるポップのように
    フォント内に表記がなく、配布物に OFL.txt を同梱しているものがあるため）。"""
    name = font["name"]
    text = " ".join(filter(None, [name.getDebugName(13), name.getDebugName(14)])).lower()
    if any(m in text for m in OPEN_LICENSE_MARKERS):
        return True
    if path is not None:
        for d in [path.parent, *list(path.parents)[1:3]]:
            for fn in ("OFL.txt", "OFL.md", "LICENSE.txt", "LICENSE"):
                lic = d / fn
                if lic.is_file():
                    try:
                        body = lic.read_text(encoding="utf-8", errors="ignore")[:4000].lower()
                    except OSError:
                        continue
                    if any(m in body for m in OPEN_LICENSE_MARKERS):
                        return True
    return False


def _read(path: str | Path) -> io.BytesIO:
    """フォントファイルをメモリに読み込む。

    ファイルを開いたまま保持すると、Windows では一時フォルダの削除やフォントの差し替えが
    「使用中」で失敗する。キャッシュしたフォントもファイルを握らないよう、常にメモリから開く。
    """
    return io.BytesIO(Path(path).read_bytes())


def open_font(path: str | Path, index: int = 0) -> TTFont:
    path = Path(path)
    if path.suffix.lower() in {".ttc", ".otc"}:
        return TTFont(_read(path), fontNumber=index, lazy=True)
    return TTFont(_read(path), lazy=True)


def list_faces(path: str | Path) -> list[FontFace]:
    path = Path(path)
    faces: list[FontFace] = []
    try:
        if path.suffix.lower() in {".ttc", ".otc"}:
            fonts = TTCollection(_read(path), lazy=True).fonts
        else:
            fonts = [TTFont(_read(path), lazy=True)]
    except Exception:
        return faces
    for i, f in enumerate(fonts):
        n = f["name"]
        lic = _is_open_license(f, path)
        if "fvar" in f and f["fvar"].instances:
            family = n.getDebugName(16) or n.getDebugName(1) or path.stem
            for inst in f["fvar"].instances:
                style = n.getDebugName(inst.subfamilyNameID) or ""
                faces.append(FontFace(str(path), i, family, style, lic, variation=style))
        else:
            # 正式なファミリー名・スタイル名（ID 16/17）を優先する。ID 1/2 は
            # 「Zen Kaku Gothic New Light / Regular」のように Windows 向けに分割されていることがある
            faces.append(FontFace(str(path), i, n.getDebugName(16) or n.getDebugName(1) or path.stem,
                                  n.getDebugName(17) or n.getDebugName(2) or "", lic))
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


_NON_JA_TAGS = (" KR", " SC", " TC", " HK", " CN", " Mono ")


def suits_japanese(face: FontFace) -> bool:
    """日本語のベースに向くか。Noto CJK の TTC などに入っている韓国・中国向けの
    フェイス（KR/SC/TC/HK）は漢字の字形が日本と違うので外す。等幅版（Mono）も外す。"""
    name = f" {face.family} "
    return not any(tag in name for tag in _NON_JA_TAGS)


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
def _instance_coords(path: str, index: int, variation: str) -> dict[str, float]:
    f = open_font(path, index)
    n = f["name"]
    for inst in f["fvar"].instances:
        if (n.getDebugName(inst.subfamilyNameID) or "") == variation:
            return dict(inst.coordinates)
    raise ValueError(f"可変フォントにインスタンス {variation!r} がありません: {path}")


@lru_cache(maxsize=64)
def _pil_font(path: str, index: int, size: int, variation: str = "") -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(_read(path), size=size, index=index)
    if variation:
        coords = _instance_coords(path, index, variation)
        tags = [a.axisTag for a in open_font(path, index)["fvar"].axes]
        font.set_variation_by_axes([coords[tag] for tag in tags])
    return font


def open_face(face: FontFace) -> TTFont:
    """フェイスを静的なフォントとして開く（可変フォントは指定インスタンスに固定する）。

    巨大な CJK の可変フォントは固定に数秒かかるので、結果はキャッシュする（_static_face）。
    """
    if not face.variation:
        return open_font(face.path, face.index)
    return _static_face(face.path, face.index, face.variation)


@lru_cache(maxsize=4)
def _static_face(path: str, index: int, variation: str) -> TTFont:
    from fontTools.varLib.instancer import instantiateVariableFont

    f = TTFont(_read(path), fontNumber=index) if Path(path).suffix.lower() in {".ttc", ".otc"} else TTFont(_read(path))
    return instantiateVariableFont(f, _instance_coords(path, index, variation), updateFontNames=False)


def has_glyph(face: FontFace, ch: str) -> bool:
    return ord(ch) in _cmap(face.path, face.index)


@lru_cache(maxsize=32)
def _cmap(path: str, index: int) -> frozenset[int]:
    return frozenset(open_font(path, index).getBestCmap().keys())


def render_glyph(face: FontFace, ch: str, px: int = config.GLYPH_PX) -> np.ndarray:
    """記入枠と同じ座標系（枠 = em 正方形、ベースライン = BASELINE_RATIO）で描画する。

    戻り値はインク=255 / 背景=0 の uint8 画像。
    """
    font = _pil_font(face.path, face.index, px, face.variation)
    img = Image.new("L", (px, px), 0)
    draw = ImageDraw.Draw(img)
    draw.text((px / 2, px * config.BASELINE_RATIO), ch, fill=255, font=font, anchor="ms")
    # アンチエイリアスの縁を残すと線幅が太く測られるので、スキャン側と同じく二値化する
    return np.where(np.asarray(img) >= 128, 255, 0).astype(np.uint8)


@lru_cache(maxsize=4096)
def glyph_metrics(face: FontFace, ch: str) -> tuple[float, float]:
    """(送り幅, 字面の幅) を em 比で返す。字面が空（スペース等）なら幅 0。"""
    from fontTools.pens.boundsPen import BoundsPen

    f = open_face(face) if face.variation else _ttfont(face.path, face.index)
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


def clear_output_caches() -> None:
    """同じパスに静的 TTF を再出力したとき、旧版の描画・収録文字・寸法を破棄する。"""
    _pil_font.cache_clear()
    _cmap.cache_clear()
    _ttfont.cache_clear()
    glyph_metrics.cache_clear()
