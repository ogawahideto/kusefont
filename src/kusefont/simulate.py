"""テスト・デモ用に「手書きっぽく記入したスキャン画像」を合成する。

既知の癖（傾き・右上がり・太さ・大きさ）を与えて記入シートを作るので、
解析結果がその値を復元できるかで、パイプライン全体の正しさを確かめられる。
紙に書かなくても開発を進められるようにするための仕組み。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .fonts import FontFace, has_glyph, render_glyph
from .template import boxes_for_page, paginate, render_page


@dataclass
class FakeHand:
    slant_deg: float = 8.0
    rise_deg: float = 3.0
    thicken_px: int = 2      # 記入枠ピクセル単位の膨張量
    size_scale: float = 0.92
    width_scale: float = 1.0
    page_rotate_deg: float = 2.0
    perspective: float = 0.02
    noise: float = 6.0
    seed: int = 0


def _hand_glyph(face: FontFace, ch: str, px: int, h: FakeHand) -> np.ndarray:
    g = render_glyph(face, ch, px).astype(np.uint8)
    cx, cy = px / 2, px * (C.BASELINE_RATIO - 0.38)  # em の中心付近
    ts, tr = math.tan(math.radians(h.slant_deg)), math.tan(math.radians(h.rise_deg))
    s, sw = h.size_scale, h.size_scale * h.width_scale
    # 画像座標（y 下向き）: x' = x - y*tan(slant), y' = y - x*tan(rise)
    A = np.array([[1, -ts], [-tr, 1]]) @ np.diag([sw, s])
    b = np.array([cx, cy]) - A @ np.array([cx, cy])
    M = np.hstack([A, b[:, None]]).astype(np.float32)
    g = cv2.warpAffine(g, M, (px, px), flags=cv2.INTER_LINEAR)
    if h.thicken_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * h.thicken_px + 1,) * 2)
        g = cv2.dilate(g, k)
    return g


def fake_scan(face: FontFace, hand: FakeHand = FakeHand(), page_index: int = 0,
              chars: str = C.TEMPLATE_CHARS) -> np.ndarray:
    """記入済みシートを撮影した風の BGR 画像を返す。"""
    rng = np.random.default_rng(hand.seed)
    page_chars = paginate(chars)[page_index]
    page = np.asarray(render_page(page_chars, page_index)).copy()
    for b in boxes_for_page(page_chars):
        if not has_glyph(face, b.char):
            continue
        g = _hand_glyph(face, b.char, b.size, hand)
        region = page[b.y:b.y + b.size, b.x:b.x + b.size]
        region[g > 127] = 35

    h, w = page.shape
    # 撮影時の傾きと台形歪み
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = hand.perspective * w
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), hand.page_rotate_deg, 1.0)
    R3 = np.vstack([R, [0, 0, 1]])
    out = cv2.warpPerspective(page, R3 @ P, (w, h), borderValue=230)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out = np.clip(out.astype(np.float32) + rng.normal(0, hand.noise, out.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
