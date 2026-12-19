"""画の向きごとに、全体・字種・文字の変形だけでは残る角度と線幅の差を測る。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
import pathops
from skimage.morphology import skeletonize

from .config import BASELINE_RATIO
from .fonts import glyph_metrics, has_glyph, render_glyph
from .transform import GlyphFrame, MappedPen, affine_for


LABELS = ("横画", "左払い方向", "縦画", "右払い方向")


@dataclass
class Segment:
    mid: np.ndarray           # 枠の中心を原点とする右・上向き座標
    axis: np.ndarray          # 単位ベクトル。筆順には依存しない
    length: float
    width: float
    group: int


def segments(image: np.ndarray, size: float = 1.) -> list[Segment]:
    """長さが枠の約 1/5 以上の直線部分を取り、中央付近の線幅を測る。"""
    px = image.shape[0]
    skel = skeletonize(image > 0).astype(np.uint8)
    unit = px * np.clip(size, .6, 1.2)
    lines = cv2.HoughLinesP(skel, 1, np.pi/360, max(8, int(unit/12)),
                            minLineLength=.14*unit, maxLineGap=.025*unit)
    if lines is None:
        return []
    dt = cv2.distanceTransform(image, cv2.DIST_L2, 5)
    out = []
    for x, y, u, v in lines.reshape(-1, 4).astype(float):
        axis = np.array([u-x, y-v])
        length = np.linalg.norm(axis)
        if length < .18 * unit:
            continue
        angle = math.degrees(math.atan2(axis[1], axis[0]))
        group = round(angle/45)
        if abs(angle - 45 * group) > 18:
            continue
        # 交差部の膨らみと線端を避ける。
        xx = np.rint(x + (u-x) * np.linspace(.18, .82, 15)).astype(int)
        yy = np.rint(y + (v-y) * np.linspace(.18, .82, 15)).astype(int)
        width = float(np.median(dt[yy, xx])) * 2 / px
        if width > 0:
            mid = np.array([(x+u)/(2*px)-.5, .5-(y+v)/(2*px)])
            out.append(Segment(mid, axis/length, length/px, width, group % 4))
    return out


def residuals(sample, base, params):
    """同じ向きで近い位置にある画を一対一で比較。字ごと・方向ごとに 1 票とする。"""
    affine = affine_for(params, GlyphFrame(1, 1, 0))
    candidates = []
    for i, line in enumerate(base):
        vec = np.array(affine.transformVector(line.axis))
        scale = np.linalg.norm(vec)
        axis = vec / scale
        # 平行な二直線の間隔の倍率は、面積の倍率を接線方向の倍率で割った値。
        width = (line.width + 2*params.weight_delta) * params.size_scale**2 * params.width_scale / scale
        mid = affine.transformVector(line.mid) + np.array([params.offset_x, params.offset_y])
        for j, other in enumerate(sample):
            if line.group != other.group:
                continue
            distance = np.linalg.norm(mid-other.mid)
            turn = math.degrees(math.atan2(axis[0]*other.axis[1] - axis[1]*other.axis[0], axis @ other.axis))
            turn = (turn + 90) % 180 - 90
            if distance <= .16 and abs(turn) <= 20:
                candidates.append((distance, i, j, turn, (other.width-width)/params.size_scale))
    values = [[] for _ in LABELS]
    used_base, used_sample = set(), set()
    for _, i, j, turn, width in sorted(candidates):
        if i in used_base or j in used_sample:
            continue
        used_base.add(i)
        used_sample.add(j)
        values[base[i].group].append((turn, width))
    return [np.median(v, axis=0) if v else None for v in values]


def profile(glyphs, face, estimate, blend):
    """画の多い字に引っ張られないよう、字ごとの中央値から再び中央値を取る。"""
    groups = [[] for _ in LABELS]
    for ch, image in glyphs.items():
        if not has_glyph(face, ch) or glyph_metrics(face, ch)[0] < .98:
            continue
        params = estimate.params_for(ch)
        if ch in estimate.per_char:
            params = params.blend(estimate.per_char[ch], blend)
        sample = segments(image, params.size_scale)
        for group, value in zip(groups, residuals(sample, segments(render_glyph(face, ch)), params)):
            if value is not None:
                group.append(value)
    return [correction(group) for group in groups]


def describe(stats, include_width):
    parts = []
    for label, group in zip(LABELS, stats):
        value = "保留" if group["count"] < 5 else f'{group["turn"]:+.2f}°'
        if include_width and group["count"] >= 5:
            value += f' / {group["thickness"]:+.4f} em'
        parts.append(f'{label} {group["count"]}字 {value}')
    return "向き別の補正（強さ 100%）　" + "、".join(parts)


def correction(values):
    """標本不足は見送り。逆方向の癖が混在する場合は補正を弱める。"""
    if not values:
        return dict(count=0, angle=None, width=None, turn=0., thickness=0.)
    med = np.median(values, axis=0)
    mad = np.median(np.abs(np.array(values)-med), axis=0)
    n = len(values)
    weight = (n/(n+6) if n >= 5 else 0.) / (1 + mad / [5., .02])
    turn, thickness = np.clip(med * weight, [-3., -.008], [3., .008])
    return dict(count=n, angle=float(med[0]), width=float(med[1]),
                turn=float(turn), thickness=float(thickness))


class _DirectionPen(MappedPen):
    """直線の中央を軸に輪郭を回す。交差する複数の画の移動は加重平均する。"""

    def __init__(self, pen, lines, shifts, strength):
        super().__init__(pen)
        self.centers, self.axes, self.half, self.width = lines
        self.normals = np.column_stack((-self.axes[:, 1], self.axes[:, 0]))
        self.turn, self.grow = shifts.T
        self.strength = strength

    def _m(self, pt):
        rel = pt - self.centers
        along = (rel*self.axes).sum(axis=1)
        across = (rel*self.normals).sum(axis=1)
        excess = np.maximum(np.abs(along) - self.half, 0)
        distance = np.hypot(excess, across) / self.width
        w = np.maximum(0, 1 - (distance/1.35)**2)**2
        # 画から離れると滑らかに減衰する。線幅の増減は表裏に半分ずつ配分。
        amount = along*self.turn + self.grow*np.clip(across/self.width, -.5, .5)
        d = (w*amount) @ self.normals / max(.7, w.sum())
        return tuple(pt + self.strength*d)


def adjust(path, image, frame, affine, stats, strength, include_width):
    """ベースの骨格と同じ座標変換を使い、対応する輪郭だけを局所変形する。"""
    if strength <= 0 or not len(path):
        return path
    centers, axes, halves, widths, shifts = [], [], [], [], []
    upm = frame.upm
    for line in segments(image):
        center = np.array([frame.advance/2, (BASELINE_RATIO-.5)*upm]) + upm*line.mid
        vec = np.array(affine.transformVector(line.axis))
        scale = np.linalg.norm(vec)
        centers.append(affine.transformPoint(center))
        axes.append(vec/scale)
        halves.append(line.length * upm * scale / 2)
        widths.append(max(.025, line.width) * upm * scale)
        group = stats[line.group]
        shifts.append([math.tan(math.radians(group["turn"])), group["thickness"]*upm if include_width else 0.])
    if not shifts or not np.any(shifts):
        return path
    lines = tuple(np.asarray(arr) for arr in (centers, axes, halves, widths))
    for s in (strength, strength/2):
        moved = pathops.Path()
        try:
            path.draw(_DirectionPen(moved.getPen(), lines, np.array(shifts), s))
            if moved.points == path.points:
                return path
            checked = pathops.Path(moved)
            checked.simplify(fix_winding=True, clockwise=True)
            if (len(checked) == len(path) and abs(checked.area-path.area) < abs(path.area)*.15
                    and abs(checked.area-moved.area) < max(1., abs(moved.area)*1e-5)):
                return moved
        except pathops.PathOpsError:
            continue
    return path
