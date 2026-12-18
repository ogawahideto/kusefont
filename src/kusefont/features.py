"""字形画像から「癖」を数値化する静的解析。

すべての特徴量は記入枠 = em 正方形の座標系（0..1 に正規化）で表す。
単体の値だけでなく、同じ文字を参照フォントで描画したものとの差分を取ることで
「その文字が本来持っている形」と「書き手の癖」を切り分ける。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from skimage.morphology import skeletonize

SLANT_RANGE_DEG = 35
HORIZONTAL_TOL_DEG = 25


@dataclass
class GlyphMetrics:
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1（正規化）
    centroid: tuple[float, float]
    ink_ratio: float
    stroke_width: float       # 線幅（em 比）
    stroke_contrast: float    # 線幅の変動係数（明朝体ほど大きい）
    slant_deg: float          # 正 = 右に傾く
    rise_deg: float | None    # 横画の右上がり角度（正 = 右上がり）。横画がなければ None
    roughness: float          # 輪郭のギザつき（0 = 滑らか）
    upright_width: float = 0.0  # 傾きを戻した状態での横幅（傾きで横幅が水増しされるのを防ぐ）

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    def to_dict(self) -> dict:
        return asdict(self)


def _slant(points_xy: np.ndarray, px: int) -> float:
    """シアー探索で傾きを推定する。垂直投影のピークが最も鋭くなる角度を選ぶ。"""
    if len(points_xy) < 10:
        return 0.0
    xs, ys = points_xy[:, 0].astype(np.float64), points_xy[:, 1].astype(np.float64)
    cy = ys.mean()

    def score(a: float) -> float:
        xp = xs + (ys - cy) * math.tan(math.radians(a))
        h = np.bincount(np.clip(np.round(xp).astype(int) + px, 0, 3 * px - 1), minlength=3 * px)
        # 投影を少しぼかしてから二乗和を取る（量子化で角度が 1° 刻みに張り付くのを防ぐ）
        h = np.convolve(h.astype(np.float64), [0.25, 0.5, 0.25], "same")
        return float((h ** 2).sum())

    # 粗く探索 → 最良点の周辺を細かく探索 → 放物線補間
    coarse = np.arange(-SLANT_RANGE_DEG, SLANT_RANGE_DEG + 0.5, 1.0)
    best = float(coarse[int(np.argmax([score(a) for a in coarse]))])
    fine = np.arange(best - 1.0, best + 1.01, 0.25)
    s = np.array([score(a) for a in fine])
    i = int(np.argmax(s))
    if 0 < i < len(fine) - 1:
        denom = s[i - 1] - 2 * s[i] + s[i + 1]
        shift = 0.5 * (s[i - 1] - s[i + 1]) / denom if denom != 0 else 0.0
        return float(fine[i] + np.clip(shift, -0.5, 0.5) * 0.25)
    return float(fine[i])


def _rise(skel: np.ndarray, px: int) -> float | None:
    lines = cv2.HoughLinesP(skel, 1, np.pi / 180, threshold=max(8, px // 10),
                            minLineLength=px * 0.22, maxLineGap=px * 0.04)
    if lines is None:
        return None
    angs, ws = [], []
    # OpenCV のバージョンで形状が (N,1,4) / (N,4) と異なるので揃える
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(np.float64):
        dx, dy = x2 - x1, y2 - y1
        if dx < 0:
            dx, dy = -dx, -dy
        ang = -math.degrees(math.atan2(dy, dx))  # 画像の y は下向きなので符号反転
        if abs(ang) <= HORIZONTAL_TOL_DEG:
            angs.append(ang)
            ws.append(math.hypot(dx, dy))
    if not angs:
        return None
    return float(np.average(angs, weights=ws))


def _roughness(binary: np.ndarray) -> float:
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    raw = sum(cv2.arcLength(c, True) for c in contours)
    smooth = 0.0
    for c in contours:
        if len(c) < 5:
            continue
        pts = c.reshape(-1, 2).astype(np.float32)
        k = 7
        pad = np.concatenate([pts[-k:], pts, pts[:k]])
        kernel = np.ones(2 * k + 1, np.float32) / (2 * k + 1)
        sm = np.stack([np.convolve(pad[:, 0], kernel, "valid"), np.convolve(pad[:, 1], kernel, "valid")], 1)
        smooth += cv2.arcLength(sm.reshape(-1, 1, 2), True)
    if smooth <= 0:
        return 0.0
    return float(max(0.0, raw / smooth - 1.0))


def measure(binary: np.ndarray) -> GlyphMetrics | None:
    """インク=255 の二値画像から特徴量を測る。インクがなければ None。"""
    px = binary.shape[0]
    ys, xs = np.nonzero(binary)
    if len(xs) < 5:
        return None
    bbox = (xs.min() / px, ys.min() / px, (xs.max() + 1) / px, (ys.max() + 1) / px)
    centroid = (xs.mean() / px, ys.mean() / px)

    skel_bool = skeletonize(binary > 0)
    skel = (skel_bool * 255).astype(np.uint8)
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    widths = dt[skel_bool] * 2.0
    if len(widths) == 0:
        widths = np.array([1.0])
    sw = float(np.median(widths)) / px
    contrast = float(np.std(widths) / max(np.mean(widths), 1e-6))

    sk_y, sk_x = np.nonzero(skel_bool)
    slant = _slant(np.stack([sk_x, sk_y], 1), px)
    xu = xs + (ys - ys.mean()) * math.tan(math.radians(slant))
    upright_w = float((xu.max() - xu.min() + 1) / px)
    return GlyphMetrics(bbox, centroid, float(binary.mean() / 255.0), sw, contrast,
                        slant, _rise(skel, px), _roughness(binary), upright_w)


@dataclass
class GlyphDelta:
    """書き手の字形 − 参照フォントの字形 の差分（= その文字の癖）。"""

    slant_deg: float
    rise_deg: float | None
    width_ratio: float | None   # 縦横比の比（>1 で横長に書く）
    size_ratio: float | None    # 字面の高さの比（縦方向の倍率）
    dx: float                   # 重心のずれ（em 比）
    dy: float
    stroke_width: float         # 書き手の線幅（絶対値, em 比）
    roughness: float            # ギザつきの差
    x_ratio: float | None = None  # 字面の幅の比（横方向の倍率）


def compare(user: GlyphMetrics, ref: GlyphMetrics) -> GlyphDelta:
    rise = None
    if user.rise_deg is not None and ref.rise_deg is not None:
        rise = user.rise_deg - ref.rise_deg
    width_ratio = size_ratio = x_ratio = None
    # 線が太いと外接矩形も線幅の分だけ広がるので、線幅の差を引いて「骨格の大きさ」で比べる
    sw_diff = user.stroke_width - ref.stroke_width
    uw, uh = user.upright_width - sw_diff, user.height - sw_diff
    rw = ref.upright_width
    # 「ー」や「1」のように片方の寸法が極端に小さい字は比率が不安定なので除外
    if min(uh, ref.height) > 0.15 and min(uw, rw) > 0.15:
        width_ratio = (uw / uh) / (rw / ref.height)
        size_ratio = uh / ref.height
        x_ratio = uw / rw
    return GlyphDelta(
        slant_deg=user.slant_deg - ref.slant_deg,
        rise_deg=rise,
        width_ratio=width_ratio,
        size_ratio=size_ratio,
        x_ratio=x_ratio,
        dx=user.centroid[0] - ref.centroid[0],
        dy=user.centroid[1] - ref.centroid[1],
        stroke_width=user.stroke_width,
        roughness=user.roughness - ref.roughness,
    )


def robust_median(values: list[float | None], default: float) -> float:
    """None を除き、外れ値（MAD の 3 倍超）を落としてから中央値を取る。"""
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return default
    med = np.median(v)
    mad = np.median(np.abs(v - med)) or 1e-9
    v = v[np.abs(v - med) <= 3 * 1.4826 * mad] if len(v) >= 5 else v
    return float(np.median(v))


def normalize_shape(binary: np.ndarray, size: int = 64) -> np.ndarray:
    """形状比較用に、バウンディングボックスで切り出して中央に正規化する。"""
    ys, xs = np.nonzero(binary)
    if len(xs) == 0:
        return np.zeros((size, size), np.float32)
    crop = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = (size - 8) / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.float32)
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop / 255.0
    return out
