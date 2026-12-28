"""字形ごとの癖（GlyphDelta）から、フォントに適用するスタイルパラメータを推定する。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np

from . import fonts, scripts, standard
from .features import GlyphDelta, compare, estimate_corner_radius, measure, robust_median

# 推定値をこの範囲にクランプする（極端な値で字形が崩れるのを防ぐ）
LIMITS = {
    "slant_deg": (-20.0, 20.0),
    "rise_deg": (-8.0, 8.0),
    "weight_delta": (-0.03, 0.05),
    "width_scale": (0.7, 1.35),
    "size_scale": (0.75, 1.2),
    "offset_x": (-0.06, 0.06),
    "offset_y": (-0.06, 0.06),
    "jitter": (0.0, 0.012),
    "tracking": (-0.1, 0.2),
    "round_out": (0.0, 0.04),
    "round_in": (0.0, 0.04),
}


# 倍率として扱うパラメータ（変化を比で伝える。それ以外は差で伝える）
_RATIO_PARAMS = {"width_scale", "size_scale"}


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
    tracking: float = 0.0        # 送り幅に足す量（em 比）。プロポーショナル字（英数字）だけに効く
    round_out: float = 0.0       # 凸角（外側の角・線端の角）を丸める半径（em 比）
    round_in: float = 0.0        # 凹角（画の付け根など内側の角）を丸める半径（em 比）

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
            tracking=self.tracking * s, round_out=self.round_out * s, round_in=self.round_in * s,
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
    # 字種（scripts.SCRIPT_*）ごとのパラメータ。大きさ・横幅・位置だけが全体値と異なる
    per_script: dict[str, StyleParams] = field(default_factory=dict)
    # 手本がフォントのときの「文字 → 左右の余白の合計（em 比）」。書いた英数字の字間をこれに合わせる
    char_sidebearings: dict[str, float] = field(default_factory=dict)
    # ベースフォントの線幅（em 比）。角を丸めすぎて線が消えないよう上限に使う
    base_stroke_width: float = 0.0
    # とめ・はね・はらいの統計（strokes.StrokeStats.to_dict）。{"user": ..., "base": ...}
    # まだフォントには反映していない（診断・表示用。docs/ROADMAP.md）
    stroke_stats: dict[str, dict] = field(default_factory=dict)
    # 全角字（かな・漢字）の大きさの基準。ビルド時にすべての字の大きさをこれで割る。
    # スキャン・スマホでは「記入枠に対してどれだけ小さく書くか」は枠の大きさに左右され、フォントの癖ではない。
    # 全角の送り幅は 1em のまま、字面の大きさをベースに揃え、字種間の大きさの比だけを癖として残す
    # （送り幅を詰めるのと字面と字間の比は同じで、縦書きや行の字送りの前提も崩れない）。
    # 手本がフォントのときは em に対する大きさに意味があるので 1.0（補正しない）。
    size_reference: float = 1.0
    # 離れた画の向き（standard.measure_parts）。文字 → 筆順の画ごとの [重心 x, 重心 y, 書く向き(度)]
    stroke_parts: dict[str, list] = field(default_factory=dict)
    # 字種ごとの平均変位場（warp.mean_fields）。書いていない字に字の中の配置の癖を伝える
    shape_fields: dict[str, list] = field(default_factory=dict)
    # 書いた漢字の部品ごとのずれ（parts.part_fields）。「字|位置」→ 格子。同じ部品を持つ書いていない漢字に移す
    part_fields: dict[str, list] = field(default_factory=dict)
    # 四角を台形に書く癖（boxes.measure）。{"single": 中が空の四角, "multi": 中に画のある四角}
    box_tapers: dict[str, float] = field(default_factory=dict)

    def set_global(self, new: StyleParams) -> None:
        """全体値を new に変え、その変化分を字種別・文字別の値にも同じだけ加える（GUI のスライダー用）。

        字種別・文字別の値があると全体値は使われないので、全体値だけを書き換えても出力が変わらない。
        倍率（横幅・大きさ）は比を掛け、それ以外は差を足す。字種間・文字間の違いはそのまま残る。
        範囲の制限（LIMITS）はかけない。全体値の範囲は GUI 側で制限していて、ここで丸めると字種間の比が崩れる。
        """
        old = self.global_params

        def shift(p: StyleParams) -> StyleParams:
            kw = {}
            for f in fields(StyleParams):
                a, b, v = getattr(old, f.name), getattr(new, f.name), getattr(p, f.name)
                if f.name in _RATIO_PARAMS:
                    kw[f.name] = v * (b / a) if a else v
                else:
                    kw[f.name] = v + (b - a)
            return StyleParams(**kw)

        self.per_script = {s: shift(p) for s, p in self.per_script.items()}
        self.per_char = {c: shift(p) for c, p in self.per_char.items()}
        self.global_params = new

    def params_for(self, ch: str | None) -> StyleParams:
        """その文字に適用する「字種レベル」のパラメータ（文字ごとの癖は含まない）。"""
        if ch is None:
            return self.global_params
        s = scripts.script_of(ch)
        if s in self.per_script:
            return self.per_script[s]
        fb = scripts.fallback_script(s)
        return self.per_script.get(fb, self.global_params) if fb else self.global_params

    def to_dict(self) -> dict:
        return {
            "global": self.global_params.to_dict(),
            "per_script": {s: p.to_dict() for s, p in self.per_script.items()},
            "char_sidebearings": self.char_sidebearings,
            "base_stroke_width": self.base_stroke_width,
            "stroke_stats": self.stroke_stats,
            "size_reference": self.size_reference,
            "stroke_parts": self.stroke_parts,
            "shape_fields": self.shape_fields,
            "part_fields": self.part_fields,
            "box_tapers": self.box_tapers,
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
            {s: StyleParams.from_dict(p) for s, p in d.get("per_script", {}).items()},
            d.get("char_sidebearings", {}),
            d.get("base_stroke_width", 0.0),
            d.get("stroke_stats", {}),
            d.get("size_reference", 1.0),  # 以前のプロジェクトは補正なし（従来の動作）
            d.get("stroke_parts", {}),
            d.get("shape_fields", {}),
            d.get("part_fields", {}),
            d.get("box_tapers", {}),
        )


def _roughness_to_jitter(r: float) -> float:
    # 経験的な係数。実データで調整する余地あり（docs/ROADMAP.md 参照）
    return r * 0.03


def _delta_to_params(d: GlyphDelta, ref_sw: float, fallback: StyleParams) -> StyleParams:
    return StyleParams(
        slant_deg=d.slant_deg if d.slant_deg is not None else fallback.slant_deg,
        rise_deg=d.rise_deg if d.rise_deg is not None else fallback.rise_deg,
        weight_delta=(d.stroke_width - ref_sw) / 2,
        width_scale=d.width_ratio if d.width_ratio is not None else fallback.width_scale,
        size_scale=d.size_ratio if d.size_ratio is not None else fallback.size_scale,
        offset_x=d.dx,
        offset_y=-d.dy,  # 画像座標（下向き）→ フォント座標（上向き）
        jitter=_roughness_to_jitter(d.roughness),
    ).clamped()


def estimate_style(user_glyphs: dict[str, np.ndarray], base: fonts.FontFace,
                   sidebearings: dict[str, float] | None = None,
                   with_strokes: bool = True) -> StyleEstimate:
    """書き手の字形とベースフォントの同じ字を比べて、全体と文字ごとの癖を推定する。

    sidebearings（文字 → 左右の余白の合計, em 比）は手本がフォントのときだけ渡される。
    あれば英数字の字間（tracking）も推定する。スキャンでは字間を測れないので 0 のまま。
    """
    deltas: dict[str, GlyphDelta] = {}
    ref_sws: list[float] = []
    rounds_out: list[float | None] = []
    rounds_in: list[float | None] = []
    stroke_parts: dict[str, list] = {}
    for ch, img in user_glyphs.items():
        if not fonts.has_glyph(base, ch):
            continue
        # 標準の書き方で縦画・横画のない字（ン・ソ・ハなど）は、傾き・右上がりを測っても意味がない
        slant_ok = standard.slant_measurable(ch) is not False
        ref_img = fonts.render_glyph(base, ch, img.shape[0])
        um = measure(img, slant_ok)
        rm = measure(ref_img, slant_ok)
        if um is None or rm is None:
            continue
        d = compare(um, rm)
        if not slant_ok:
            d.slant_deg = None
        if standard.rise_measurable(ch) is False:
            d.rise_deg = None
        deltas[ch] = d
        parts = standard.measure_parts(ch, img)
        if parts is not None:
            stroke_parts[ch] = [[float(x), float(y), None if a is None else float(a)] for x, y, a in parts]
        ref_sws.append(rm.stroke_width)
        rounds_out.append(estimate_corner_radius(img, ref_img, um.stroke_width, rm.stroke_width))
        rounds_in.append(estimate_corner_radius(img, ref_img, um.stroke_width, rm.stroke_width, True))
    if not deltas:
        return StyleEstimate(StyleParams())

    ds = list(deltas.values())
    ref_sw = float(np.median(ref_sws))
    user_sw = robust_median([d.stroke_width for d in ds], ref_sw)
    g = StyleParams(
        slant_deg=robust_median([d.slant_deg for d in ds], 0.0),
        rise_deg=robust_median([d.rise_deg for d in ds], 0.0),
        weight_delta=(user_sw - ref_sw) / 2,
        **_scales(ds, 1.0, 1.0),
        offset_x=robust_median([d.dx for d in ds], 0.0),
        offset_y=-robust_median([d.dy for d in ds], 0.0),
        jitter=_roughness_to_jitter(robust_median([d.roughness for d in ds], 0.0)),
        round_out=robust_median(rounds_out, 0.0),
        round_in=robust_median(rounds_in, 0.0),
    ).clamped()

    per_script = _estimate_per_script(deltas, g)
    if sidebearings:
        per_script = _estimate_tracking(per_script, g, sidebearings, base)
    per_char = {}
    for ch, d in deltas.items():
        fb = per_script.get(scripts.script_of(ch), g)
        # 線幅と角の丸みは 1 文字だけだと不安定なので、文字ごとの値は全体値に寄せておく
        per_char[ch] = replace(_delta_to_params(d, ref_sw, fb), weight_delta=g.weight_delta,
                               round_out=g.round_out, round_in=g.round_in)
    return StyleEstimate(g, per_char, {c: d.__dict__ for c, d in deltas.items()}, list(deltas), per_script,
                         dict(sidebearings or {}), ref_sw,
                         _stroke_stats(user_glyphs, base, list(deltas)) if with_strokes else {},
                         1.0 if sidebearings else _fullwidth_size(deltas, base, g.size_scale),
                         stroke_parts)


def _fullwidth_size(deltas: dict[str, GlyphDelta], base: fonts.FontFace, fallback: float) -> float:
    """全角字（ベースで送り幅が 1em の字）の大きさの中央値。全角字が少なければ全体値。"""
    ds = [d for ch, d in deltas.items() if fonts.glyph_metrics(base, ch)[0] >= 0.98]
    if len(ds) < MIN_CHARS_PER_SCRIPT:
        return fallback
    size = _scales(ds, 1.0, fallback)["size_scale"]
    lo, hi = LIMITS["size_scale"]
    return float(np.clip(size, lo, hi))


MIN_CHARS_PER_SCRIPT = 3


def _estimate_tracking(per_script: dict[str, StyleParams], g: StyleParams,
                       sidebearings: dict[str, float], base: fonts.FontFace) -> dict[str, StyleParams]:
    """プロポーショナル字の字間を字種ごとに推定する。

    変形後の余白は「ベースの余白 × 横の倍率」になるので、手本の余白との差を tracking にする。
    全角字（仮名・漢字）は送り幅を 1em のまま保つ方針なので推定しない。
    """
    groups: dict[str, list[float]] = {}
    for ch, sb_target in sidebearings.items():
        if not fonts.has_glyph(base, ch):
            continue
        adv, ink_w = fonts.glyph_metrics(base, ch)
        if adv >= 0.98:  # 全角
            continue
        s = scripts.script_of(ch)
        p = per_script.get(s, g)
        predicted = (adv - ink_w) * p.width_scale * p.size_scale
        groups.setdefault(s, []).append(sb_target - predicted)
    out = dict(per_script)
    for s, vals in groups.items():
        if len(vals) >= MIN_CHARS_PER_SCRIPT:
            out[s] = replace(out.get(s, g), tracking=robust_median(vals, 0.0)).clamped()
    return out


def _scales(ds: list[GlyphDelta], width_fb: float, size_fb: float) -> dict[str, float]:
    """縦の倍率と横の倍率をそれぞれ独立に中央値で求め、size_scale / width_scale に直す。

    字ごとの縦横比の比をそのまま集計すると、「い」のように高さだけ大きく違う字に
    横幅の推定が引きずられるので、縦と横を別々に集計してから割る。
    """
    sy = robust_median([d.size_ratio for d in ds], float("nan"))
    sx = robust_median([d.x_ratio for d in ds], float("nan"))
    if not (np.isfinite(sx) and np.isfinite(sy)):
        return {"width_scale": width_fb, "size_scale": size_fb}
    return {"width_scale": sx / sy, "size_scale": sy}


def _estimate_per_script(deltas: dict[str, GlyphDelta], g: StyleParams) -> dict[str, StyleParams]:
    """字種ごとに大きさ・横幅・位置を推定する。

    手書きでは「仮名を漢字より小さく書く」「英小文字を大きめに書く」など、字種で大きさが
    変わることが多い。傾き・右上がり・太さは字種によらず一貫しやすいので全体値を使う。
    サンプルが少ない字種は全体値のまま。
    """
    groups: dict[str, list[GlyphDelta]] = {}
    for ch, d in deltas.items():
        groups.setdefault(scripts.script_of(ch), []).append(d)
    out = {}
    for s, ds in groups.items():
        if len(ds) < MIN_CHARS_PER_SCRIPT:
            continue
        out[s] = replace(
            g,
            **_scales(ds, g.width_scale, g.size_scale),
            offset_x=robust_median([d.dx for d in ds], g.offset_x),
            offset_y=-robust_median([d.dy for d in ds], -g.offset_y),
        ).clamped()
    return out


def _stroke_stats(user_glyphs: dict[str, np.ndarray], base: fonts.FontFace, chars: list[str]) -> dict[str, dict]:
    """書き手とベースフォントの、とめ・はね・はらいの統計を同じ字で比べられるように集計する。"""
    from .strokes import detect_endpoints, summarize

    user_eps, base_eps = [], []
    for ch in chars:
        img = user_glyphs[ch]
        user_eps += detect_endpoints(img)[0]
        base_eps += detect_endpoints(fonts.render_glyph(base, ch, img.shape[0]))[0]
    return {"user": summarize(user_eps).to_dict(), "base": summarize(base_eps).to_dict()}
