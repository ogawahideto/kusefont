"""スキャン画像（または写真）から記入枠ごとの字形を取り出す。すべて静的処理。

1. ArUco マーカー検出 → ページ番号の特定とホモグラフィ推定（台形補正）
2. 正規化したページ上で、テンプレートと同じ計算式で記入枠を切り出す
3. 二値化・ノイズ除去して、記入枠 = em 正方形の座標系でグリフ画像にする
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .io_utils import imread
from .template import boxes_for_page, marker_rects_px, page_size_px, paginate


@dataclass
class ScanResult:
    page_index: int
    glyphs: dict[str, np.ndarray] = field(default_factory=dict)  # 文字 -> 二値画像(インク=255)
    empty: list[str] = field(default_factory=list)
    markers_found: int = 0


class ScanError(RuntimeError):
    pass


def _detector() -> cv2.aruco.ArucoDetector:
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, C.ARUCO_DICT))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(d, params)


def rectify(gray: np.ndarray) -> tuple[int, np.ndarray, int]:
    """マーカーからページ番号を判定し、正規ページ座標へ射影変換した画像を返す。"""
    corners, ids, _ = _detector().detectMarkers(gray)
    if ids is None or len(ids) < 2:
        raise ScanError("マーカーが 2 個以上見つかりません。四隅の黒い四角が写るように撮影してください。")
    ids = ids.flatten().tolist()
    page = Counter(i // 4 for i in ids).most_common(1)[0][0]

    rects = marker_rects_px()
    src, dst = [], []
    for cs, mid in zip(corners, ids):
        if mid // 4 != page:
            continue
        x, y, s = rects[mid % 4]
        src.extend(cs.reshape(4, 2).tolist())
        dst.extend([(x, y), (x + s, y), (x + s, y + s), (x, y + s)])
    if len(src) < 8:
        raise ScanError("同じページのマーカーが 2 個以上必要です。")
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 5.0)
    if H is None:
        raise ScanError("台形補正に失敗しました。")
    w, h = page_size_px()
    warped = cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return page, warped, len(src) // 4


def _ink_threshold(page_gray: np.ndarray, boxes) -> float:
    """記入枠の中身だけを集めて大津の閾値を求める（枠線・ガイドの影響を避ける）。"""
    samples = []
    for b in boxes:
        ins = int(b.size * 0.12)
        samples.append(page_gray[b.y + ins:b.y + b.size - ins, b.x + ins:b.x + b.size - ins].ravel())
    allpx = np.concatenate(samples)
    t, _ = cv2.threshold(allpx.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 白紙が多いと閾値が紙のムラに寄るので上限をかける（ガイド線 205 より十分下）
    return float(min(t, 175.0))


def _clean(binary: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def extract_glyphs(page_gray: np.ndarray, page_chars: str, page_index: int = 0) -> ScanResult:
    boxes = boxes_for_page(page_chars)
    t = _ink_threshold(page_gray, boxes)
    res = ScanResult(page_index)
    for b in boxes:
        crop = page_gray[b.y:b.y + b.size, b.x:b.x + b.size]
        binary = np.where(crop < t, 255, 0).astype(np.uint8)
        inset = max(2, int(b.size * C.BOX_INSET_RATIO))
        binary[:inset, :] = 0
        binary[-inset:, :] = 0
        binary[:, :inset] = 0
        binary[:, -inset:] = 0
        binary = _clean(binary, min_area=max(6, b.size * b.size // 4000))
        g = cv2.resize(binary, (C.GLYPH_PX, C.GLYPH_PX), interpolation=cv2.INTER_AREA)
        g = np.where(g >= 96, 255, 0).astype(np.uint8)
        if g.mean() / 255.0 < C.MIN_INK_RATIO:
            res.empty.append(b.char)
        else:
            res.glyphs[b.char] = g
    return res


def scan_image(path_or_img, template_chars: str = C.TEMPLATE_CHARS) -> ScanResult:
    img = imread(path_or_img) if isinstance(path_or_img, (str, Path)) else path_or_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    page, warped, n = rectify(gray)
    pages = paginate(template_chars)
    if page >= len(pages):
        raise ScanError(f"ページ番号 {page + 1} はこのテンプレートにありません。")
    res = extract_glyphs(warped, pages[page], page)
    res.markers_found = n
    return res


def scan_many(paths, template_chars: str = C.TEMPLATE_CHARS) -> tuple[dict[str, np.ndarray], list[str]]:
    """複数ページをまとめて読む。戻り値: (文字->画像, 警告メッセージ)"""
    glyphs: dict[str, np.ndarray] = {}
    warnings: list[str] = []
    for p in paths:
        try:
            r = scan_image(p, template_chars)
        except ScanError as e:
            warnings.append(f"{Path(p).name}: {e}")
            continue
        glyphs.update(r.glyphs)
        if r.markers_found < 4:
            warnings.append(f"{Path(p).name}: マーカーが {r.markers_found}/4 個しか見つかりませんでした（精度が落ちる可能性あり）")
    return glyphs, warnings


def load_phone_json(path_or_text) -> tuple[dict[str, np.ndarray], list[str]]:
    """スマホ記入ページ（web/phone.html）が書き出した JSON を読む。

    戻り値は scan_many と同じ (文字->画像, 警告)。画像はスキャンと同じ形式
    （GLYPH_PX 四方、インク=255・背景=0 の二値）。
    """
    import base64
    import json

    p = Path(str(path_or_text)) if not str(path_or_text).lstrip().startswith("{") else None
    text = p.read_text(encoding="utf-8-sig") if p is not None else str(path_or_text)
    doc = json.loads(text)
    if doc.get("format") != "kusefont-phone":
        raise ScanError("スマホ記入ページの書き出しファイルではありません。")
    glyphs: dict[str, np.ndarray] = {}
    warnings: list[str] = []
    for ch, item in doc.get("chars", {}).items():
        url = item.get("png", "")
        try:
            raw = base64.b64decode(url.split(",", 1)[1])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError("decode")
        except Exception:
            warnings.append(f"{ch}: 画像を読めませんでした")
            continue
        if img.shape != (C.GLYPH_PX, C.GLYPH_PX):
            img = cv2.resize(img, (C.GLYPH_PX, C.GLYPH_PX), interpolation=cv2.INTER_AREA)
        img = np.where(img >= 96, 255, 0).astype(np.uint8)
        if img.mean() / 255.0 < C.MIN_INK_RATIO:
            continue
        glyphs[ch] = img
    return glyphs, warnings
