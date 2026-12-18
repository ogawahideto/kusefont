"""字形ごとの癖（GlyphDelta）から、フォントに適用するスタイルパラメータを推定する。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np

from . import fonts
from .features import GlyphDelta, compare, measure, robust_median

# 推定値をこの範囲にクランプする（極端な値で字形が崩れるのを防ぐ）
LIMITS = {
    "slant_deg": (-20.0, 20.0),
    "rise_deg": (-8.0, 8.0),
    "weight_delta": (-0.03, 0.05),
    "width_scale": (0.8, 1.2),
    "size_scale": (0.8, 1.1),
    "offset_x": (-0.06, 0.06),
    "offset_y": (-0.06, 0.06),
    "jitter": (0.0, 0.012),
}


@dataclass
class StyleParams:
    slant_deg: float = 0.0       # 水平シアー（正 = 右傾き）
    rise_deg: float = 0.0        # 垂直シアー（正 = 右上がり）
    weight_delta: float = 0.0    # 輪郭のオフセット量（em 比、片側）
    width_scale: float = 1.0     # 字面の横方向スケール
    size_scale: float = 1.0      # 字面の全体スケール
    offset_x: float = 0.0        # 字面の位置ずれ（em 比、右が正）
    offset_y: float = 0.0        # 字面の位置ずれ（em 比、上が正 = フォント座標系）
    jitter: float = 0.0          # 輪郭の揺らぎ振幅（em 比）

    def clamped(self) -> "StyleParams":
        kw = {}
        for f in fields(self):
            lo, hi = LIMITS[f.name]
            kw[f.name] = float(np.clip(getattr(self, f.name), lo, hi))
        return StyleParams(**kw)

    def scaled(self, strength: float) -> "StyleParams":
        """癖の強さ（0 = ベースフォントそのまま, 1 = 推定どおり）で補間する。"""
        s = strength
        return StyleParams(
            slant_deg=self.slant_deg * s, rise_deg=self.rise_deg * s,
            weight_delta=self.weight_delta * s,
            width_scale=1 + (self.width_scale - 1) * s, size_scale=1 + (self.size_scale - 1) * s,
            offset_x=self.offset_x * s, offset_y=self.offset_y * s, jitter=self.jitter * s,
        )

    def blend(self, other: "StyleParams", t: float) -> "StyleParams":
        """self と other を t (0..1) で線形補間する。"""
        return StyleParams(**{f.name: (1 - t) * getattr(self, f.name) + t * getattr(other, f.name)
                              for f in fields(self)})

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "StyleParams":
        names = {f.name for f in fields(StyleParams)}
        return StyleParams(**{k: float(v) for k, v in d.items() if k in names})


@dataclass
class StyleEstimate:
    global_params: StyleParams
    per_char: dict[str, StyleParams] = field(default_factory=dict)
    deltas: dict[str, dict] = field(default_factory=dict)  # 診断用
    used_chars: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "global": self.global_params.to_dict(),
            "per_char": {c: p.to_dict() for c, p in self.per_char.items()},
            "deltas": self.deltas,
            "used_chars": self.used_chars,
        }

    @staticmethod
    def from_dict(d: dict) -> "StyleEstimate":
        return StyleEstimate(
            StyleParams.from_dict(d["global"]),
            {c: StyleParams.from_dict(p) for c, p in d.get("per_char", {}).items()},
            d.get("deltas", {}), d.get("used_chars", []),
        )


def _roughness_to_jitter(r: float) -> float:
    # 経験的な係数。実データで調整する余地あり（docs/ROADMAP.md 参照）
    return r * 0.03


def _delta_to_params(d: GlyphDelta, ref_sw: float, fallback: StyleParams) -> StyleParams:
    return StyleParams(
        slant_deg=d.slant_deg,
        rise_deg=d.rise_deg if d.rise_deg is not None else fallback.rise_deg,
        weight_delta=(d.stroke_width - ref_sw) / 2,
        width_scale=d.width_ratio if d.width_ratio is not None else fallback.width_scale,
        size_scale=d.size_ratio if d.size_ratio is not None else fallback.size_scale,
        offset_x=d.dx,
        offset_y=-d.dy,  # 画像座標（下向き）→ フォント座標（上向き）
        jitter=_roughness_to_jitter(d.roughness),
    ).clamped()


def estimate_style(user_glyphs: dict[str, np.ndarray], base: fonts.FontFace) -> StyleEstimate:
    """書き手の字形とベースフォントの同じ字を比べて、全体と文字ごとの癖を推定する。"""
    deltas: dict[str, GlyphDelta] = {}
    ref_sws: list[float] = []
    for ch, img in user_glyphs.items():
        if not fonts.has_glyph(base, ch):
            continue
        um = measure(img)
        rm = measure(fonts.render_glyph(base, ch, img.shape[0]))
        if um is None or rm is None:
            continue
        deltas[ch] = compare(um, rm)
        ref_sws.append(rm.stroke_width)
    if not deltas:
        return StyleEstimate(StyleParams())

    ds = list(deltas.values())
    ref_sw = float(np.median(ref_sws))
    user_sw = robust_median([d.stroke_width for d in ds], ref_sw)
    g = StyleParams(
        slant_deg=robust_median([d.slant_deg for d in ds], 0.0),
        rise_deg=robust_median([d.rise_deg for d in ds], 0.0),
        weight_delta=(user_sw - ref_sw) / 2,
        width_scale=robust_median([d.width_ratio for d in ds], 1.0),
        size_scale=robust_median([d.size_ratio for d in ds], 1.0),
        offset_x=robust_median([d.dx for d in ds], 0.0),
        offset_y=-robust_median([d.dy for d in ds], 0.0),
        jitter=_roughness_to_jitter(robust_median([d.roughness for d in ds], 0.0)),
    ).clamped()

    per_char = {ch: _delta_to_params(d, ref_sw, g) for ch, d in deltas.items()}
    # 線幅は 1 文字だけだと不安定なので、文字ごとの値は全体値に寄せておく
    per_char = {ch: replace(p, weight_delta=g.weight_delta) for ch, p in per_char.items()}
    return StyleEstimate(g, per_char, {c: d.__dict__ for c, d in deltas.items()}, list(deltas))
