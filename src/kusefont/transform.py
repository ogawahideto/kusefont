"""StyleParams をグリフのアウトライン（ベクター）に適用する。

ラスタ画像を変形するのではなく、ベースフォントの輪郭そのものを
オフセット（太さ）→ アフィン変形（大きさ・傾き・右上がり・位置）→ 揺らぎ
の順に加工するので、品質（ヒンティング以外）はベースフォントのまま保たれる。
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
import pathops
from fontTools.misc.transform import Transform
from fontTools.pens.filterPen import FilterPen
from fontTools.pens.transformPen import TransformPen

from .style import StyleParams


@dataclass(frozen=True)
class GlyphFrame:
    """変形の基準になる座標（フォント単位）。"""

    upm: int
    advance: int
    center_y: float  # 字面の垂直中心（typoAscender と typoDescender の中点）
    letter_spacing: float = 0.0  # ユーザー指定の字間（em 比）。全グリフの送り幅に足す
    max_round: float = 0.04      # 角を丸める半径の上限（em 比）。線の半幅より小さくする


class MappedPen(FilterPen):
    """輪郭点と制御点に同じ座標変換を適用する。"""

    def _m(self, pt):
        raise NotImplementedError

    def moveTo(self, pt):
        self._outPen.moveTo(self._m(pt))

    def lineTo(self, pt):
        self._outPen.lineTo(self._m(pt))

    def curveTo(self, *pts):
        self._outPen.curveTo(*[self._m(p) for p in pts])

    def qCurveTo(self, *pts):
        self._outPen.qCurveTo(*[self._m(p) if p is not None else None for p in pts])


class SubdividePen(FilterPen):
    """長い直線・曲線を、長さ step 以下の区間に分けてから次のペンへ渡す。
    位置によって変わる座標変換（台形・変位場）を、角の点だけでなく辺の途中にも効かせるために使う。"""

    def __init__(self, outPen, step: float):
        super().__init__(outPen)
        self.step = max(step, 1.0)
        self._cur = self._start = None

    def moveTo(self, pt):
        self._cur = self._start = pt
        self._outPen.moveTo(pt)

    def lineTo(self, pt):
        x0, y0 = self._cur
        n = max(1, int(math.ceil(math.hypot(pt[0] - x0, pt[1] - y0) / self.step)))
        for i in range(1, n):
            self._outPen.lineTo((x0 + (pt[0] - x0) * i / n, y0 + (pt[1] - y0) * i / n))
        self._outPen.lineTo(pt)
        self._cur = pt

    def curveTo(self, *pts):
        from fontTools.misc.bezierTools import splitCubicAtT
        if len(pts) != 3:
            self._outPen.curveTo(*pts)
            self._cur = pts[-1]
            return
        p0 = self._cur
        length = sum(math.dist(a, b) for a, b in zip((p0,) + pts[:-1], pts))
        n = max(1, int(math.ceil(length / self.step)))
        segs = splitCubicAtT(p0, *pts, *[i / n for i in range(1, n)]) if n > 1 else [(p0,) + pts]
        for seg in segs:
            self._outPen.curveTo(*seg[1:])
        self._cur = pts[-1]

    def qCurveTo(self, *pts):
        from fontTools.misc.bezierTools import splitQuadraticAtT
        from fontTools.pens.basePen import decomposeQuadraticSegment
        if pts[-1] is None or len(pts) < 2:
            self._outPen.qCurveTo(*pts)
            self._cur = pts[-1]
            return
        for c, e in decomposeQuadraticSegment(pts):
            p0 = self._cur
            n = max(1, int(math.ceil((math.dist(p0, c) + math.dist(c, e)) / self.step)))
            segs = splitQuadraticAtT(p0, c, e, *[i / n for i in range(1, n)]) if n > 1 else [(p0, c, e)]
            for seg in segs:
                self._outPen.qCurveTo(*seg[1:])
            self._cur = e

    def closePath(self):
        # 閉じるときの暗黙の直線（最後の点 → 始点）も分ける。分けないと、その辺だけ両端しか動かない
        if self._cur is not None and self._start is not None and self._cur != self._start:
            x0, y0 = self._cur
            x1, y1 = self._start
            n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / self.step)))
            for i in range(1, n):
                self._outPen.lineTo((x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n))
        self._outPen.closePath()
        self._cur = self._start = None

    def endPath(self):
        self._outPen.endPath()
        self._cur = self._start = None


class DisplacePen(MappedPen):
    """すべての点（制御点含む）を滑らかな変位場で動かす。

    同じ変位場で全点を動かすので、曲線の滑らかさは保たれる。
    """

    def __init__(self, outPen, amp: float, wavelength: float, seed: int):
        super().__init__(outPen)
        self.amp, self.k = amp, 2 * math.pi / wavelength
        r = [((seed >> (i * 5)) & 31) / 31 * 2 * math.pi for i in range(4)]
        self.ph = r

    def _m(self, pt):
        x, y = pt
        k, p = self.k, self.ph
        dx = self.amp * (math.sin(k * y + p[0]) + 0.5 * math.sin(2.3 * k * x + p[1]))
        dy = self.amp * (math.sin(k * x + p[2]) + 0.5 * math.sin(2.1 * k * y + p[3]))
        return (x + dx, y + dy)


def _offset(path: pathops.Path, delta: float, round_join: bool = False) -> pathops.Path:
    """輪郭を delta（フォント単位, 片側）だけ太らせる/細らせる。

    太さの調整では角をとがったまま保つため、既定は留め継ぎ（マイター）。
    round_join=True にすると角が半径 delta で丸まる（角の丸み処理で使う）。
    丸め継ぎで細らせると「口」の内側の角が丸くなってしまうので、太さの調整には使わない。
    """
    if abs(delta) < 0.5:
        return path
    # Skia のブール演算は、ごく稀に数値的に解けずに失敗する（はちまるポップ手本・一部ベースで発生）。
    # 例外にならず、輪郭の大半が消えた結果を返すこともある（Klee One の「W・ろ・差」などを、
    # 一度細らせた輪郭からさらに細らせたとき。帯の輪郭の整理が壊れる）。
    # 面積の変化がありえない大きさなら、座標を 0.5 単位の格子に揃えてやり直し、それでもだめなら幅を少し変える。
    # すべて失敗したら変形は諦めて元の輪郭を返す（1 グリフの太さや角が少し違うだけで済む）。
    # 失敗の回数は OFFSET_FAILURES で数え、書き出し時に報告する。
    snapped = None
    for d, snap in ((delta, False), (delta, True), (delta * 0.97, True), (delta * 1.03, True)):
        if snap and snapped is None:
            snapped = _snap(path)
        out = _offset_once(snapped if snap else path, d, round_join)
        if out is not None:
            return out
    OFFSET_FAILURES.append(delta)
    return path


def _snap(path: pathops.Path, q: float = 0.5) -> pathops.Path:
    """すべての点を q 単位の格子に揃える（ブール演算の結果にできるごく短い線分を潰す）。"""

    class SnapPen(MappedPen):
        def _m(self, pt):
            return (round(pt[0] / q) * q, round(pt[1] / q) * q)

    out = pathops.Path()
    path.draw(SnapPen(out.getPen()))
    try:
        out.simplify(fix_winding=True)
    except pathops.PathOpsError:
        return path
    return out


def _offset_once(path: pathops.Path, delta: float, round_join: bool) -> pathops.Path | None:
    stroke = pathops.Path(path)
    join = pathops.LineJoin.ROUND_JOIN if round_join else pathops.LineJoin.MITER_JOIN
    stroke.stroke(abs(delta) * 2, pathops.LineCap.BUTT_CAP, join, 4)
    stroke.convertConicsToQuads()
    # ストローク輪郭は線が交差する所で自己交差するので、先に整理しないと
    # 「き」の横画のように合成後に塗りが抜ける（tests/test_pipeline.py の回帰テスト参照）
    # 帯（輪郭の両側に幅 |delta|）の面積。整理前の値は ≒ 輪郭の長さ × 2|delta| で、重なりを除くと少し減るだけ
    band = abs(stroke.area)
    try:
        stroke.simplify(fix_winding=True)
        if abs(stroke.area) > band * 1.05:
            return None
        op = pathops.PathOp.UNION if delta > 0 else pathops.PathOp.DIFFERENCE
        out = pathops.op(path, stroke, op, fix_winding=True)
    except pathops.PathOpsError:
        return None
    # 増減は帯の片側分（約半分）に、輪郭ごとの角の回り込み（最大で π·delta² ずつ）を足した程度のはず。
    # Skia は帯の向きを取り違え、穴（高の口など）や斜めの画の間を塗りつぶすことがある（帳・塙・蘭が潰れた）。
    # そのときは帯の 0.55〜0.9 倍ほど増減するので、見込みを BAND_SLACK 以上超えたら壊れているとみなしてやり直す
    expect = band / 2 + math.pi * delta * delta * len(list(path.contours))
    if abs(abs(out.area) - abs(path.area)) > expect + BAND_SLACK * band:
        return None
    return out


BAND_SLACK = 0.03  # オフセットでの面積の増減が見込みを超えてよい量（帯の面積に対する比）

# 輪郭のオフセットに失敗した回数（builder が書き出しのたびにリセットして数える）
OFFSET_FAILURES: list[float] = []


def round_corners(path: pathops.Path, params: StyleParams, frame: GlyphFrame) -> pathops.Path:
    """凸角はオープニング（細らせて戻す）、凹角はクロージング（太らせて戻す）で丸める。

    ベクターのまま処理するので輪郭の品質は落ちない。半径が線の半幅を超えると線が消えるので、
    frame.max_round で上限をかける。
    """
    lim = frame.max_round * frame.upm
    r_out = min(params.round_out * frame.upm, lim)
    r_in = min(params.round_in * frame.upm, lim)
    # オープニング：細らせる（凸角はとがったまま）→ 丸め継ぎで太らせる（凸角が半径 r で丸まる）
    if r_out >= 1:
        path = _offset(_offset(path, -r_out), r_out, round_join=True)
    # クロージング：丸め継ぎで太らせる → 細らせる（凹角だけが半径 r で丸まる）
    # クロージングは幅 2r より狭いすき間や、斜めの画どうしが作る鋭い谷も埋めてしまう（帳・蘭・塙などが潰れた）。
    # 足された部分が角の丸みにしては厚すぎる字では、凹角の丸めをやめる
    if r_in >= 1:
        closed = _offset(_offset(path, r_in, round_join=True), -r_in)
        if _fills_gaps(path, closed, r_in):
            ROUND_SKIPPED.append(r_in)
        else:
            path = closed
    return path


FILL_LIMIT = 0.45  # 足された部分の最大の厚み（内接円の半径）が r のこの倍を超えたら、すき間を埋めたとみなす
# 凹角の丸めをやめた回数（確認用。builder が書き出しのたびにリセットする）
ROUND_SKIPPED: list[float] = []


def _fills_gaps(before: pathops.Path, after: pathops.Path, r: float) -> bool:
    """after − before（クロージングで足された部分）が、角の丸みより厚い塊を含むか。
    直角の角の丸みで足される部分の厚みは r の 0.2 倍ほど。すき間や鋭い谷を埋めるとそれより厚くなる。"""
    import cv2
    import numpy as np
    from .warp import _FlattenPen

    try:
        diff = pathops.op(after, before, pathops.PathOp.DIFFERENCE, fix_winding=True)
    except pathops.PathOpsError:
        return True
    if abs(diff.area) < r * r * 0.05:
        return False
    s = 6.0 / r  # 半径 r が 6 画素になる倍率
    x0, y0, x1, y1 = diff.bounds
    w, h = int((x1 - x0) * s) + 4, int((y1 - y0) * s) + 4
    if w * h > 4_000_000:
        return False
    pen = _FlattenPen()
    diff.draw(pen)
    polys = [np.round((np.array(poly) - (x0, y0)) * s * 16 + 32).astype(np.int32)
             for poly in pen.polys if len(poly) > 2]
    if not polys:
        return False
    img = np.zeros((h, w), np.uint8)
    cv2.fillPoly(img, polys, 255, lineType=cv2.LINE_8, shift=4)
    thick = float(cv2.distanceTransform(img, cv2.DIST_L2, 5).max()) / s
    return thick > FILL_LIMIT * r


def affine_for(params: StyleParams, frame: GlyphFrame,
               center: tuple[float, float] | None = None) -> Transform:
    """center（既定は em の中心）を基準に変形する。

    癖の計測（大きさの比・重心のずれ）は字面の中心基準なので、実際のグリフには
    字面の中心を渡す。em の中心で拡大すると、下寄りの字（英小文字など）が上下に動いてしまう。
    """
    cx, cy = center if center is not None else (frame.advance / 2, frame.center_y)
    # 送り幅が変わる字（プロポーショナル字）は、送り幅の中央に字面が残るよう半分ずらす
    shift = (new_advance(params, frame) - frame.advance) / 2
    t = Transform().translate(cx + shift, cy)
    t = t.translate(params.offset_x * frame.upm, params.offset_y * frame.upm)
    # 垂直シアー（右上がり）: y' = y + x*tan(rise)
    t = t.transform((1, math.tan(math.radians(params.rise_deg)), 0, 1, 0, 0))
    # 水平シアー（傾き）: x' = x + y*tan(slant)
    t = t.transform((1, 0, math.tan(math.radians(params.slant_deg)), 1, 0, 0))
    t = t.scale(params.size_scale * params.width_scale, params.size_scale)
    return t.translate(-cx, -cy)


def transform_path(src: pathops.Path, params: StyleParams, frame: GlyphFrame,
                   glyph_name: str = "") -> pathops.Path:
    x0, y0, x1, y1 = src.bounds
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    path = pathops.Path(src)
    # 可変フォント（Noto Sans JP など）は画ごとの輪郭が重なったまま入っている。
    # 重なりを残したまま細らせると、重なった輪郭の境界まで削られて画の交点に割れ目ができる。
    try:
        path.simplify(fix_winding=True)
    except pathops.PathOpsError:
        OFFSET_FAILURES.append(0.0)
    path = _offset(path, params.weight_delta * frame.upm)
    path = round_corners(path, params, frame)

    out = pathops.Path()
    pen = out.getPen()
    if params.jitter > 0:
        seed = zlib.crc32(glyph_name.encode("utf-8"))
        pen = DisplacePen(pen, params.jitter * frame.upm, wavelength=frame.upm * 0.35, seed=seed)
    path.draw(TransformPen(pen, affine_for(params, frame, center)))
    # TrueType の向き（外側が時計回り）に揃え、重なりを解消する
    try:
        out.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        OFFSET_FAILURES.append(0.0)
    return out


def new_advance(params: StyleParams, frame: GlyphFrame) -> int:
    """全角（advance == UPM）は送り幅を保つ。プロポーショナル字は横幅に追従させ、字間を足す。

    frame.letter_spacing（ユーザー指定の字間）は全角・プロポーショナルの両方に足す。
    """
    extra = frame.letter_spacing * frame.upm
    if frame.advance >= frame.upm * 0.98:
        return max(0, int(round(frame.advance + extra)))
    adv = frame.advance * params.width_scale * params.size_scale + params.tracking * frame.upm + extra
    return max(0, int(round(adv)))


def is_proportional(frame: GlyphFrame) -> bool:
    return frame.advance < frame.upm * 0.98


def place_proportional(path: pathops.Path, src_bounds: tuple[float, float, float, float],
                       params: StyleParams, frame: GlyphFrame, target_sb: float | None = None,
                       target_weight: float = 0.0) -> tuple[pathops.Path, int]:
    """変形後の字面の左右に余白を付け直し、(位置を直したパス, 送り幅) を返す。

    余白の合計 = ベースの余白 × 横の倍率 + tracking
      target_sb（手本フォントでのこの字の余白, em 比）があれば target_weight の比率でそちらに寄せる。
    左右の配分はベースの比率を保ち、字面の位置ずれの癖（offset_x）は左右の差として残す。
    最後にユーザー指定の字間（letter_spacing）を左右に半分ずつ足す。
    文字ごとの癖で横幅が変わっても、字面と送り幅が食い違わない。
    """
    upm = frame.upm
    k = params.width_scale * params.size_scale
    lsb_b = src_bounds[0]
    rsb_b = frame.advance - src_bounds[2]
    sb_base = lsb_b + rsb_b  # 'j' のように字面がはみ出す字では 0 や負になりうる
    sb = sb_base * k + params.tracking * upm
    if target_sb is not None and target_weight > 0:
        sb += target_weight * (target_sb * upm - sb)
    # 左右の配分。余白がほぼ無い字は比率が発散するので半々にする
    share = float(np.clip(lsb_b / sb_base, -1.0, 2.0)) if abs(sb_base) > upm * 0.01 else 0.5
    extra = frame.letter_spacing * upm
    lsb = sb * share + params.offset_x * upm + extra / 2
    rsb = sb * (1 - share) - params.offset_x * upm + extra / 2
    x0, _, x1, _ = path.bounds
    moved = pathops.Path()
    path.draw(TransformPen(moved.getPen(), Transform().translate(lsb - x0, 0)))
    return moved, max(0, int(round(lsb + (x1 - x0) + rsb)))
