"""記入用テンプレート（A4・ArUco マーカー付き）の生成と、そのレイアウト計算。

レイアウトは文字列とページ番号から決定的に計算できるので、
スキャン側も同じ関数で記入枠の位置を求める（JSON を持ち回る必要がない）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config as C
from .fonts import system_label_font_path


@dataclass(frozen=True)
class Box:
    char: str
    x: int  # 記入枠左上（ページ座標 px）
    y: int
    size: int


def page_size_px() -> tuple[int, int]:
    return C.mm_to_px(C.PAGE_W_MM), C.mm_to_px(C.PAGE_H_MM)


def chars_per_page() -> int:
    return C.GRID_COLS * C.GRID_ROWS


def paginate(chars: str) -> list[str]:
    n = chars_per_page()
    pages = [chars[i:i + n] for i in range(0, len(chars), n)]
    if len(pages) > C.MAX_PAGES:
        raise ValueError(f"文字数が多すぎます（最大 {C.MAX_PAGES * n} 字）")
    return pages


def marker_corners_px() -> dict[int, tuple[int, int]]:
    """各マーカー（0:左上 1:右上 2:右下 3:左下）の外側の角の座標。"""
    w, h = page_size_px()
    m = C.mm_to_px(C.MARGIN_MM)
    return {0: (m, m), 1: (w - m, m), 2: (w - m, h - m), 3: (m, h - m)}


def marker_rects_px() -> dict[int, tuple[int, int, int]]:
    """各マーカーの左上座標と一辺 (x, y, size)。"""
    w, h = page_size_px()
    m = C.mm_to_px(C.MARGIN_MM)
    s = C.mm_to_px(C.MARKER_MM)
    return {0: (m, m, s), 1: (w - m - s, m, s), 2: (w - m - s, h - m - s, s), 3: (m, h - m - s, s)}


def boxes_for_page(page_chars: str) -> list[Box]:
    w, _ = page_size_px()
    cell_w = C.mm_to_px(C.CELL_MM)
    cell_h = C.mm_to_px(C.LABEL_MM + C.BOX_MM + 2.0)
    box = C.mm_to_px(C.BOX_MM)
    left = (w - cell_w * C.GRID_COLS) // 2
    top = C.mm_to_px(C.GRID_TOP_MM)
    out = []
    for i, ch in enumerate(page_chars):
        r, c = divmod(i, C.GRID_COLS)
        x = left + c * cell_w + (cell_w - box) // 2
        y = top + r * cell_h + C.mm_to_px(C.LABEL_MM)
        out.append(Box(ch, x, y, box))
    return out


def _aruco_dict():
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.ARUCO_DICT))


def render_page(page_chars: str, page_index: int) -> Image.Image:
    w, h = page_size_px()
    img = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(img)

    # ArUco マーカー
    d = _aruco_dict()
    for k, (x, y, s) in marker_rects_px().items():
        marker = cv2.aruco.generateImageMarker(d, page_index * 4 + k, s)
        img.paste(Image.fromarray(marker), (x, y))

    font_path = system_label_font_path()
    label_font = ImageFont.truetype(font_path, C.mm_to_px(3.6)) if font_path else ImageFont.load_default()
    title_font = ImageFont.truetype(font_path, C.mm_to_px(4.5)) if font_path else ImageFont.load_default()
    draw.text((w // 2, C.mm_to_px(C.MARGIN_MM + C.MARKER_MM / 2)),
              f"KuseFont 記入シート  p.{page_index + 1}", fill=0, font=title_font, anchor="mm")

    for b in boxes_for_page(page_chars):
        # ラベル（記入枠の外）
        draw.text((b.x + b.size // 2, b.y - C.mm_to_px(0.8)), b.char, fill=90, font=label_font, anchor="md")
        # 記入枠
        draw.rectangle([b.x, b.y, b.x + b.size, b.y + b.size], outline=0, width=3)
        # ベースラインのガイド（薄いグレー。二値化で消える濃さにしている）
        by = b.y + int(b.size * C.BASELINE_RATIO)
        for x in range(b.x + 6, b.x + b.size - 6, 14):
            draw.line([x, by, x + 6, by], fill=205, width=2)
    return img


def generate_template(out_dir: str | Path, chars: str = C.TEMPLATE_CHARS) -> list[Path]:
    """ページごとの PNG と、まとめた PDF を書き出す。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages = [render_page(pc, i) for i, pc in enumerate(paginate(chars))]
    paths = []
    for i, p in enumerate(pages):
        fp = out_dir / f"template_p{i + 1}.png"
        p.save(fp, dpi=(C.DPI, C.DPI))
        paths.append(fp)
    pdf = out_dir / "template.pdf"
    pages[0].convert("RGB").save(pdf, save_all=True, resolution=C.DPI,
                                 append_images=[p.convert("RGB") for p in pages[1:]])
    paths.append(pdf)
    return paths
