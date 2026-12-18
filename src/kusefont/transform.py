"""StyleParams をグリフのアウトライン（ベクター）に適用する。

ラスタ画像を変形するのではなく、ベースフォントの輪郭そのものを
オフセット（太さ）→ アフィン変形（大きさ・傾き・右上がり・位置）→ 揺らぎ
の順に加工するので、品質（ヒンティング以外）はベースフォントのまま保たれる。
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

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


class DisplacePen(FilterPen):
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

    def moveTo(self, pt):
        self._outPen.moveTo(self._m(pt))

    def lineTo(self, pt):
        self._outPen.lineTo(self._m(pt))

    def curveTo(self, *pts):
        self._outPen.curveTo(*[self._m(p) for p in pts])

    def qCurveTo(self, *pts):
        self._outPen.qCurveTo(*[self._m(p) if p is not None else None for p in pts])


def _offset(path: pathops.Path, delta: float) -> pathops.Path:
    """輪郭を delta（フォント単位, 片側）だけ太らせる/細らせる。"""
    if abs(delta) < 0.5:
        return path
    stroke = pathops.Path(path)
    stroke.stroke(abs(delta) * 2, pathops.LineCap.ROUND_CAP, pathops.LineJoin.ROUND_JOIN, 4)
    stroke.convertConicsToQuads()
    op = pathops.PathOp.UNION if delta > 0 else pathops.PathOp.DIFFERENCE
    return pathops.op(path, stroke, op, fix_winding=True)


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
    path = _offset(pathops.Path(src), params.weight_delta * frame.upm)

    out = pathops.Path()
    pen = out.getPen()
    if params.jitter > 0:
        seed = zlib.crc32(glyph_name.encode("utf-8"))
        pen = DisplacePen(pen, params.jitter * frame.upm, wavelength=frame.upm * 0.35, seed=seed)
    path.draw(TransformPen(pen, affine_for(params, frame, center)))
    # TrueType の向き（外側が時計回り）に揃え、重なりを解消する
    out.simplify(fix_winding=True, clockwise=True)
    return out


def new_advance(params: StyleParams, frame: GlyphFrame) -> int:
    """全角（advance == UPM）は送り幅を保つ。プロポーショナル字は横幅に追従させる。"""
    if frame.advance >= frame.upm * 0.98:
        return frame.advance
    return max(0, int(round(frame.advance * params.width_scale * params.size_scale)))
