"""書いた字に合わせてベースの輪郭を滑らかに動かす（字ごとの非剛体変形。docs/NEXT_STEPS.md の B）。

字全体の変形（transform.py：傾き・大きさ・縦横比など）では、角の曲がり方・はらいの反り・
画の間隔や配置の癖は移せない。ここでは次の手順で字の中の形を手書きに寄せる。

1. 変形済みのベースの字を記入枠と同じ座標系で描く。
2. 手書きの字を骨格にしてから、ベースと同じ線幅で太らせる（線幅の違いを形の違いと取り違えないため）。
   さらにインクの外接矩形をベースに合わせる（大きさと位置は transform.py の仕事なので、ここでは動かさない）。
3. 両者をぼかした画像のオプティカルフローで「ベース → 手書き」の変位場を求め、強くぼかして滑らかにする。
4. 輪郭の点（制御点を含む）を変位場で動かす。全点を同じ滑らかな場で動かすので、
   曲線の滑らかさと線の太さはほぼ保たれる。

書いた字にしか効かない（未記入字に癖を伝えるのは NEXT_STEPS の C）。
手本との重なりが良くならない字や、輪郭が壊れた字は元の形のまま残す。
"""
from __future__ import annotations

import cv2
import numpy as np
import pathops
from fontTools.pens.basePen import BasePen
from skimage.morphology import skeletonize

from .config import BASELINE_RATIO
from .transform import GlyphFrame, MappedPen, SubdividePen

# 輪郭を動かす前に、長い直線・曲線をこの長さ（em 比）以下に分ける。
# 角にしか点のない長い辺は、分けないと両端しか動かず、途中が変位場に従わない
SUBDIVIDE = 0.03


def _pen(mapped, step: float):
    return SubdividePen(mapped, step) if step > 0 else mapped

SMOOTH = 0.05     # 変位場をぼかす幅（記入枠の一辺比）。小さいと線がうねり、大きいと癖が薄まる
MAX_SHIFT = 0.10  # 動かす量の上限（記入枠の一辺比）
MAX_STRAIN = 0.5  # 局所的な伸び縮みの上限。超えると線が潰れたり太ったりするので場全体を弱める
PAD = 0.25        # 記入枠の外（ディセンダーなど）も扱えるよう、上下左右に足す余白（一辺比）

# 直近の build で変形した字（確認用）
APPLIED: list[str] = []
FIELDS: dict = {}  # 手書きに寄せる変形を使った字 → その変位場（太さ違いで使い回す）


class _FlattenPen(BasePen):
    """曲線を折れ線にして、輪郭ごとの点列を集める。"""

    def __init__(self, steps: int = 8):
        super().__init__(None)
        self.steps = steps
        self.polys: list[list[tuple[float, float]]] = []

    def _moveTo(self, pt):
        self.polys.append([pt])

    def _lineTo(self, pt):
        self.polys[-1].append(pt)

    def _curveToOne(self, p1, p2, p3):
        p0 = np.array(self._getCurrentPoint())
        p1, p2, p3 = map(np.array, (p1, p2, p3))
        for t in np.linspace(0, 1, self.steps + 1)[1:]:
            u = 1 - t
            self.polys[-1].append(tuple(u**3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t**3 * p3))

    def _qCurveToOne(self, p1, p2):
        p0 = np.array(self._getCurrentPoint())
        p1, p2 = np.array(p1), np.array(p2)
        for t in np.linspace(0, 1, self.steps + 1)[1:]:
            u = 1 - t
            self.polys[-1].append(tuple(u * u * p0 + 2 * u * t * p1 + t * t * p2))


def _to_px(frame: GlyphFrame, px: int):
    """フォント座標 → 余白付きの作業画像の座標（中は fonts.render_glyph と同じ配置）。"""
    s = px / frame.upm
    pad = round(px * PAD)

    def f(x, y):
        return pad + px / 2 + (x - frame.advance / 2) * s, pad + px * BASELINE_RATIO - y * s
    return f


def _padded(img: np.ndarray) -> np.ndarray:
    pad = round(img.shape[0] * PAD)
    return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)


def rasterize(path: pathops.Path, frame: GlyphFrame, px: int) -> np.ndarray:
    pen = _FlattenPen()
    path.draw(pen)
    f = _to_px(frame, px)
    polys = [np.round(np.array([f(x, y) for x, y in poly]) * 16).astype(np.int32)
             for poly in pen.polys if len(poly) > 2]
    n = px + 2 * round(px * PAD)
    img = np.zeros((n, n), np.uint8)
    if polys:
        # 整理済みの輪郭は重なりがないので、偶奇規則で塗っても非ゼロ規則と同じになる
        cv2.fillPoly(img, polys, 255, lineType=cv2.LINE_8, shift=4)
    return img


def _stroke_px(img: np.ndarray) -> float:
    """線幅（画素）。インクの面積 ÷ 骨格の長さ。"""
    skel = skeletonize(img > 0).sum()
    return float((img > 0).sum() / max(skel, 1))


def _bbox(img: np.ndarray):
    ys, xs = np.nonzero(img)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def redraw(img: np.ndarray, width: float) -> np.ndarray:
    """骨格を取り、決まった線幅の丸ペンで描き直す。手書きとベースを同じ条件にそろえて比べるため
    （線幅や線の端の形の違いを、形の違いと取り違えない）。"""
    skel = skeletonize(img > 127).astype(np.uint8) * 255
    r = max(1, int(round(width / 2)))
    return cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def target_image(user: np.ndarray, base_redrawn: np.ndarray, width: float) -> np.ndarray | None:
    """手書きの字を描き直し、外接矩形を描き直したベースに合わせる
    （大きさと位置は transform.py の仕事なので、ここでは字の中の形だけを比べる）。"""
    if (user > 127).sum() < 10 or not base_redrawn.any():
        return None
    thick = redraw(user, width)
    ux0, uy0, ux1, uy1 = _bbox(thick)
    bx0, by0, bx1, by1 = _bbox(base_redrawn)
    # 線幅の分を除いた骨格の範囲で倍率を決める。縦線 1 本のような薄い字は倍率を 1 にする
    def scale(u0, u1, b0, b1):
        uw, bw = (u1 - u0) - width, (b1 - b0) - width
        return bw / uw if uw > 4 and bw > 4 else 1.0
    sx, sy = scale(ux0, ux1, bx0, bx1), scale(uy0, uy1, by0, by1)
    m = np.float32([[sx, 0, (bx0 + bx1) / 2 - sx * (ux0 + ux1) / 2],
                    [0, sy, (by0 + by1) / 2 - sy * (uy0 + uy1) / 2]])
    n = base_redrawn.shape[0]
    # 倍率をかけた後に描き直すと線幅がそろうので、骨格を移してから太らせ直す
    skel = cv2.warpAffine(skeletonize(user > 127).astype(np.uint8) * 255, m, (n, n), flags=cv2.INTER_LINEAR)
    return redraw(np.where(skel > 0, 255, 0).astype(np.uint8), width)


def flow_field(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """ベースの各画素をどれだけ動かせば手書きに重なるか（画素単位, x・y）。滑らかにしてある。"""
    px = base.shape[0] / (1 + 2 * PAD)
    soft = lambda im: cv2.GaussianBlur(im, (0, 0), px * 0.015)  # noqa: E731
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(soft(base), soft(target), None)
    # ベースのインクの所の変位だけを信用し、重み付きでぼかして周りに広げる
    ink = (base > 0).astype(np.float32)
    sigma = px * SMOOTH
    w = cv2.GaussianBlur(ink, (0, 0), sigma)
    smooth = np.stack([cv2.GaussianBlur(flow[..., i] * ink, (0, 0), sigma) for i in range(2)], -1)
    smooth /= np.maximum(w, 1e-3)[..., None]
    mag = np.linalg.norm(smooth, axis=-1, keepdims=True)
    smooth = smooth * np.minimum(1, MAX_SHIFT * px / np.maximum(mag, 1e-6))
    # 変位の勾配（局所的な伸び縮み・ずれ）がインクの上で大きすぎるなら、場全体を弱める
    gy0, gx0 = np.gradient(smooth[..., 0])
    gy1, gx1 = np.gradient(smooth[..., 1])
    strain = np.max(np.abs(np.stack([gx0, gy0, gx1, gy1]))[:, ink > 0], initial=0.0)
    if strain > MAX_STRAIN:
        smooth *= MAX_STRAIN / strain
    return smooth


def _sample(field: np.ndarray, u: float, v: float) -> np.ndarray:
    """field を (u, v) で双線形補間して読む。"""
    h, w = field.shape[:2]
    u = min(max(u, 0.0), w - 1.001)
    v = min(max(v, 0.0), h - 1.001)
    j, i = int(u), int(v)
    a, b = u - j, v - i
    return ((1 - a) * (1 - b) * field[i, j] + a * (1 - b) * field[i, j + 1]
            + (1 - a) * b * field[i + 1, j] + a * b * field[i + 1, j + 1])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def _closeness(a: np.ndarray, b: np.ndarray) -> float:
    """ぼかした画像どうしの重なり。線幅 1〜2 画素のずれで大きく変わらないようにする。"""
    px = a.shape[0]
    k = px * 0.01
    return _iou(cv2.GaussianBlur(a, (0, 0), k) > 64, cv2.GaussianBlur(b, (0, 0), k) > 64)


def warp_flow(path: pathops.Path, frame: GlyphFrame, user: np.ndarray, strength: float):
    """path を手書き user に寄せる変位場（画素単位、画素数 px の格子）を返す。
    手本に近づかない・線がつぶれるなら None。"""
    if strength <= 0 or len(path) == 0 or user is None:
        return None
    px = user.shape[0]
    base = rasterize(path, frame, px)
    if not base.any():
        return None
    width = max(2.0, _stroke_px(base))
    base_r = redraw(base, width)
    target = target_image(_padded(user), base_r, width)
    if target is None:
        return None
    flow = flow_field(base_r, target) * strength
    out = apply_flow(path, frame, flow)
    if out is None:
        return None
    if _closeness(redraw(rasterize(out, frame, px), width), target) <= _closeness(base_r, target) + 0.01:
        return None
    return flow


def apply_flow(path: pathops.Path, frame: GlyphFrame, flow: np.ndarray):
    """変位場 flow（余白付きの作業画像の格子）で path の輪郭点を動かす。
    面積が大きく変わる（線がつぶれた・裏返った）なら None。"""
    px = round(flow.shape[0] / (1 + 2 * PAD))
    to_px = _to_px(frame, px)
    scale = frame.upm / px

    class WarpPen(MappedPen):
        def _m(self, pt):
            u, v = to_px(*pt)
            # 双線形補間で変位を読む（最近傍だと隣り合う点がずれて輪郭が波打つ）
            fx = _sample(flow, u, v)
            return (pt[0] + float(fx[0]) * scale, pt[1] - float(fx[1]) * scale)

    out = pathops.Path()
    path.draw(_pen(WarpPen(out.getPen()), SUBDIVIDE * frame.upm))
    try:
        out.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return None
    if not 0.8 < abs(out.area) / max(abs(path.area), 1) < 1.25:
        return None
    return out


def warp_path(path: pathops.Path, frame: GlyphFrame, user: np.ndarray, strength: float) -> pathops.Path:
    """path（変形済みのベースの字）の形を手書き user に寄せる。良くならなければ path を返す。"""
    flow = warp_flow(path, frame, user, strength)
    if flow is None:
        return path
    return apply_flow(path, frame, flow)


# --- 未記入字へ伝える（NEXT_STEPS の C）-------------------------------------
# 書いた字ごとの変位場から、傾き・大きさ・位置で説明できる部分（アフィン変換）を除き、
# 残った「非線形な配置の癖」（重心の高さ、上下・左右の配分、内側への寄りなど）を、
# 字の外接矩形で正規化した格子の上で字種ごとに平均する。字ごとの偶然の崩れは平均で打ち消し合い、
# どの字にも共通する癖だけが残る。これを書いていない字に当てる。

GRID = 8              # 平均変位場の格子の細かさ
MIN_CHARS = 6         # 字種ごとの平均に必要な字数。足りなければ全角・半角でまとめた平均を使う
FIELD_LIMIT = 0.08    # 平均変位場の大きさの上限（外接矩形比）

_FULL = ("hiragana", "katakana", "kanji")
_HALF = ("latin_upper", "latin_lower", "digit")


def char_residual(base_img: np.ndarray, user: np.ndarray, keep_rotation: bool = False):
    """1 字の変位（ベース → 手書き）から、傾き・大きさ・位置で説明できる部分を除いた残り。

    ベースのインクの画素ごとに (x, y, 残りの変位 dx, dy) を返す。座標は余白なしの記入枠の画素。
    keep_rotation=True なら、除くのは位置と縦横の倍率だけにする。部品ごとのずれを測るとき用：
    「偏だけが上がる」は、アフィンで除くと字全体の右下がり（回転）に吸われてしまう。
    """
    pad = round(base_img.shape[0] * PAD)
    base = _padded(base_img)
    if not base.any() or (user > 127).sum() < 10:
        return None
    width = max(2.0, _stroke_px(base))
    base_r = redraw(base, width)
    target = target_image(_padded(user), base_r, width)
    if target is None:
        return None
    flow = flow_field(base_r, target)
    ys, xs = np.nonzero(base > 0)
    if len(xs) < 20:
        return None
    d = flow[ys, xs]
    # アフィン成分（傾き・大きさ・位置）を最小二乗で除く。そこは transform.py が受け持つ
    one = np.ones_like(xs, dtype=np.float64)
    if keep_rotation:
        r = d.astype(np.float64).copy()
        for k, coord in ((0, xs), (1, ys)):
            P = np.column_stack([coord, one])
            coef, *_ = np.linalg.lstsq(P, d[:, k], rcond=None)
            r[:, k] -= P @ coef
    else:
        P = np.column_stack([xs, ys, one])
        coef, *_ = np.linalg.lstsq(P, d, rcond=None)
        r = d - P @ coef
    return xs - pad, ys - pad, r


def grid_field(xs, ys, r, box):
    """画素ごとの変位を、box（外接矩形）で正規化した GRID×GRID 格子にガウス重みで集める。(値, 重み)。"""
    x0, y0, x1, y1 = box
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    u, v = (xs - x0) / w, (ys - y0) / h
    r = r / np.array([w, h])
    g = (np.arange(GRID) + 0.5) / GRID
    sig = 0.6 / GRID
    wu = np.exp(-((u[None, :] - g[:, None]) ** 2) / (2 * sig * sig))  # (GRID, n)
    wv = np.exp(-((v[None, :] - g[:, None]) ** 2) / (2 * sig * sig))
    W = wv @ wu.T  # (GRID_v, GRID_u)
    val = np.stack([(wv * r[:, i]) @ wu.T for i in range(2)], -1)
    return val, W


def _char_field(base_img: np.ndarray, user: np.ndarray):
    """1 字の非線形な変位場を、外接矩形で正規化した GRID×GRID 格子に集める。(値, 重み) を返す。"""
    got = char_residual(base_img, user)
    if got is None:
        return None
    xs, ys, r = got
    return grid_field(xs, ys, r, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def mean_fields(glyphs: dict[str, np.ndarray], base) -> dict[str, list]:
    """字種ごとの平均変位場（格子 GRID×GRID×2、外接矩形比）。書いた字が少ない字種は全角・半角の平均で補う。"""
    from .fonts import render_glyph
    from .scripts import script_of

    acc: dict[str, list] = {}
    for ch, img in glyphs.items():
        s = script_of(ch)
        if s not in _FULL + _HALF:
            continue
        got = _char_field(render_glyph(base, ch), img)
        if got is None:
            continue
        val, W = got
        n = W / max(W.max(), 1e-9)  # 字ごとの重みを揃える（インクの多い字が勝たないように）
        for key in (s, "full" if s in _FULL else "half"):
            a = acc.setdefault(key, [np.zeros((GRID, GRID, 2)), np.zeros((GRID, GRID)), 0])
            a[0] += val / np.maximum(W, 1e-9)[..., None] * n[..., None]
            a[1] += n
            a[2] += 1
    means = {}
    for key, (sv, sw, count) in acc.items():
        if count < MIN_CHARS:
            continue
        m = sv / np.maximum(sw, 1e-9)[..., None]
        # 書いた字のインクがほとんど来ない格子点は信用しない（0 に寄せる）
        m *= np.clip(sw / max(count * 0.3, 1e-9), 0, 1)[..., None]
        m = np.clip(m, -FIELD_LIMIT, FIELD_LIMIT)
        means[key] = m.round(5).tolist()
    for s in _FULL + _HALF:
        if s not in means:
            pooled = means.get("full" if s in _FULL else "half")
            if pooled is not None:
                means[s] = pooled
    return {s: means[s] for s in _FULL + _HALF if s in means}


def apply_mean_field(path: pathops.Path, field: list, strength: float) -> pathops.Path:
    """平均変位場を、字の外接矩形に合わせて輪郭に当てる。崩れたら path を返す。"""
    if strength <= 0 or not field or len(path) == 0:
        return path
    grid = np.asarray(field, np.float32)
    # 格子を細かく補間して、点の位置で滑らかに読めるようにする
    fine = cv2.resize(grid, (64, 64), interpolation=cv2.INTER_CUBIC)
    x0, y0, x1, y1 = path.bounds
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)

    class FieldPen(MappedPen):
        def _m(self, pt):
            u = (pt[0] - x0) / w
            v = (y1 - pt[1]) / h  # 格子は画像と同じく上が 0
            # 格子のセル中心 (i+0.5)/GRID と 64 分割の中心を合わせて読む
            d = _sample(fine, u * 64 - 0.5, v * 64 - 0.5) * strength
            return (pt[0] + float(d[0]) * w, pt[1] - float(d[1]) * h)

    out = pathops.Path()
    path.draw(_pen(FieldPen(out.getPen()), SUBDIVIDE * max(w, h)))
    try:
        out.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return path
    if not 0.85 < abs(out.area) / max(abs(path.area), 1) < 1.18:
        return path
    return out
