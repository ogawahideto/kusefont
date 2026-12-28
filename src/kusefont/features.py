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
    # 縦に近い線があるか。無い字（人・八・ン・ソなど）は投影から求めた傾きに意味がない
    has_vertical: bool = True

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


VERTICAL_TOL_DEG = 15


def _has_vertical(skel: np.ndarray, px: int) -> bool:
    """骨格に縦に近い（垂直から VERTICAL_TOL_DEG 以内の）十分長い線があるか。"""
    lines = cv2.HoughLinesP(skel, 1, np.pi / 180, threshold=max(8, px // 10),
                            minLineLength=px * 0.22, maxLineGap=px * 0.04)
    if lines is None:
        return False
    for x1, y1, x2, y2 in lines.reshape(-1, 4).astype(np.float64):
        if abs(math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1))) - 90) <= VERTICAL_TOL_DEG:
            return True
    return False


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


def measure(binary: np.ndarray, slant: bool = True) -> GlyphMetrics | None:
    """インク=255 の二値画像から特徴量を測る。インクがなければ None。

    slant=False のときは傾きを測らず 0 とする（縦画のない字。standard.slant_measurable）。
    """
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
    slant = _slant(np.stack([sk_x, sk_y], 1), px) if slant else 0.0
    xu = xs + (ys - ys.mean()) * math.tan(math.radians(slant))
    upright_w = float((xu.max() - xu.min() + 1) / px)
    return GlyphMetrics(bbox, centroid, float(binary.mean() / 255.0), sw, contrast,
                        slant, _rise(skel, px), _roughness(binary), upright_w, _has_vertical(skel, px))


@dataclass
class GlyphDelta:
    """書き手の字形 − 参照フォントの字形 の差分（= その文字の癖）。"""

    slant_deg: float | None     # 縦画がなく傾きを測れない字は None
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
        slant_deg=user.slant_deg - ref.slant_deg if user.has_vertical and ref.has_vertical else None,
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


# --- 角の丸み -------------------------------------------------------------------------
# 円盤でオープニングすると「半径より鋭い凸角」だけが削れ、クロージングすると凹角だけが埋まる。
# 鋭い角 1 個あたりの増減は r² × (1 - π/4) 程度なので、増減面積 / r² は「鋭い角の数」に比例し、
# 線幅によらない。書き手の字とベースの字でこの値を比べれば、角の丸さの違いがわかる。

def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def corner_score(binary: np.ndarray, r: int, concave: bool = False) -> float:
    """半径 r（px）より鋭い凸角（concave=True なら凹角）の量。

    オープニングで削れる部分のうち、角が削れたものは r² 程度の小さな塊になる。
    一方、半径より細い線やはらいの先端が削れると細長い大きな塊になる。
    後者を数えると「線の細さ」が角の鋭さに混ざるので、面積が r² を超える塊は除外する。
    """
    if r < 1:
        return 0.0
    if concave:
        changed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _disk(r)) > binary
    else:
        changed = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _disk(r)) < binary
    n, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    return float(areas[areas <= r * r].sum()) / (r * r)


def round_corners_raster(binary: np.ndarray, r: int, concave: bool = False) -> np.ndarray:
    """ラスタ上で角を半径 r（px）に丸める（推定のためのシミュレーション）。"""
    if r < 1:
        return binary
    op = cv2.MORPH_CLOSE if concave else cv2.MORPH_OPEN
    return cv2.morphologyEx(binary, op, _disk(r))


def estimate_corner_radius(user: np.ndarray, ref: np.ndarray, user_sw: float, ref_sw: float,
                           concave: bool = False) -> float | None:
    """ref の角をどれだけ丸めれば user の角の鋭さに一致するか（em 比）。

    測定半径 r0 は両者の細い方の線幅の 35%（線を消さない範囲で、角を拾える大きさ）。
    候補の丸め半径はベースの線の半幅の 90% まで（それ以上だと線自体が消える）。
    """
    px = user.shape[0]
    r0 = int(round(0.35 * min(user_sw, ref_sw) * px))
    if r0 < 2:
        return None  # 解像度が足りない
    target = corner_score(user, r0, concave)
    r_max = int(0.9 * ref_sw * px / 2)
    best_r, best_err = 0, abs(corner_score(ref, r0, concave) - target)
    for r in range(1, max(r_max, 0) + 1):
        err = abs(corner_score(round_corners_raster(ref, r, concave), r0, concave) - target)
        if err < best_err:
            best_r, best_err = r, err
    return best_r / px
