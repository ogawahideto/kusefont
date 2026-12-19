"""手書き風フォントを「正解」にしたベンチマーク。

手本フォント（例: Klee One）から癖を推定し、ベースフォントに適用した結果が
手本にどれだけ近づいたかを数値で測る。アルゴリズム改善の効果を確かめるために使う。

指標:
    shape_dist  形状埋め込み（HOG または ONNX）のコサイン距離。小さいほど近い
    iou         記入枠座標系で重ねたときのインクの重なり率。大きいほど近い
    sb_err      英数字の左右の余白（送り幅 − 字面の幅）の誤差の平均（em 比）。小さいほど字間が近い
    fw_sb_err   全角字（かな・漢字）の左右の余白の誤差の平均（em 比）。組んだときの字間の近さ
    corner_err  凸角の鋭さ（features.corner_score）の差の平均。小さいほど角の丸さが近い
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .ai.embedding import embed
from .fonts import FontFace, glyph_metrics, has_glyph, list_faces, render_glyph
from .scripts import DIGIT, LATIN_LOWER, LATIN_UPPER, script_of
from .pipeline import Project


@dataclass
class BenchResult:
    target: str
    before_shape: float
    after_shape: float
    before_iou: float
    after_iou: float
    before_sb_err: float = 0.0
    after_sb_err: float = 0.0
    before_corner_err: float = 0.0
    after_corner_err: float = 0.0
    before_fw_sb_err: float = 0.0
    after_fw_sb_err: float = 0.0

    def line(self) -> str:
        return (f"{self.target:20s} 形状距離 {self.before_shape:.3f} → {self.after_shape:.3f}   "
                f"重なり {self.before_iou:.3f} → {self.after_iou:.3f}   "
                f"余白誤差 {self.before_sb_err:.3f} → {self.after_sb_err:.3f}   "
                f"全角余白誤差 {self.before_fw_sb_err:.3f} → {self.after_fw_sb_err:.3f}   "
                f"角誤差 {self.before_corner_err:.1f} → {self.after_corner_err:.1f}")


def corner_error(target: FontFace, other: FontFace, chars: str) -> float:
    """凸角の鋭さの差。測定半径は両者の細い方の線幅の 35%（推定と同じ条件。線そのものは削らない）。"""
    from .features import corner_score, measure
    errs = []
    for c in chars:
        a, b = render_glyph(target, c), render_glyph(other, c)
        ma, mb = measure(a), measure(b)
        if ma is None or mb is None:
            continue
        r0 = int(round(0.35 * min(ma.stroke_width, mb.stroke_width) * a.shape[0]))
        if r0 >= 2:
            errs.append(abs(corner_score(a, r0) - corner_score(b, r0)))
    return float(np.mean(errs)) if errs else 0.0


def sidebearing_error(target: FontFace, other: FontFace, chars: str, fullwidth: bool = False) -> float:
    """左右の余白の合計（送り幅 − 字面の幅）の差の平均。fullwidth=True なら英数字以外（かな・漢字）で測る。"""
    errs = []
    for c in chars:
        if (script_of(c) in (LATIN_UPPER, LATIN_LOWER, DIGIT)) != fullwidth:
            ta, tw = glyph_metrics(target, c)
            oa, ow = glyph_metrics(other, c)
            errs.append(abs((ta - tw) - (oa - ow)))
    return float(np.mean(errs)) if errs else 0.0


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def compare_fonts(target: FontFace, other: FontFace, chars: str) -> tuple[float, float]:
    t = [render_glyph(target, c) for c in chars]
    o = [render_glyph(other, c) for c in chars]
    shape = float(1 - np.mean(np.sum(embed(t) * embed(o), axis=1)))
    return shape, float(np.mean([_iou(a, b) for a, b in zip(t, o)]))


def bench(target: FontFace, base: FontFace, chars: str = config.TEMPLATE_CHARS,
          strength: float = 1.0, per_char_blend: float = 0.5,
          directions: str | None = None) -> BenchResult:
    chars = "".join(c for c in chars if has_glyph(target, c) and has_glyph(base, c))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        proj = Project(Path(d) / "proj", family_name="KuseBench", charset=chars,
                      strength=strength, per_char_blend=per_char_blend)
        proj.import_font(target, chars)
        proj.base = base
        proj.analyze()
        stats = proj.direction_profile() if directions else None
        out = proj.build(Path(d) / "bench.ttf", directions=stats, direction_width=directions == "both")
        generated = list_faces(out)[0]
        before = compare_fonts(target, base, chars)
        after = compare_fonts(target, generated, chars)
        sb_before = sidebearing_error(target, base, chars)
        sb_after = sidebearing_error(target, generated, chars)
        c_before = corner_error(target, base, chars)
        c_after = corner_error(target, generated, chars)
        fw_before = sidebearing_error(target, base, chars, fullwidth=True)
        fw_after = sidebearing_error(target, generated, chars, fullwidth=True)
    return BenchResult(target.family, before[0], after[0], before[1], after[1], sb_before, sb_after,
                       c_before, c_after, fw_before, fw_after)


def track_tip(before: np.ndarray, after: np.ndarray, x: float, y: float) -> tuple[float, float, float] | None:
    """元の終点 (em 比) 周辺の濃淡を追跡し、右・下方向の移動量 (em) と相関を返す。

    変形後に骨格の端点が消えても測れる。探索範囲の端や相関が低い場合は保留する。
    """
    import cv2

    if before.ndim != 2 or before.shape != after.shape or before.shape[0] != before.shape[1]:
        raise ValueError("同じ大きさの正方形の字形画像を指定してください。")
    px = before.shape[0]
    radius, search = max(3, round(.08 * px)), max(2, round(.045 * px))
    cx, cy = round(x * px), round(y * px)
    if not (0 <= cx < px and 0 <= cy < px):
        return None

    def patch(image, r):
        pad = np.pad(image.astype(np.float32), r)
        return pad[cy:cy+2*r+1, cx:cx+2*r+1]

    tip = patch(before, radius)
    if not np.ptp(tip):
        return None
    scores = cv2.matchTemplate(patch(after, radius + search), tip, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    dx, dy = u - search, v - search
    if score < .8 or max(abs(dx), abs(dy)) == search:
        return None
    return dx / px, dy / px, score


def contour_distance(a: np.ndarray, b: np.ndarray) -> float:
    """輪郭から相手側の最近傍輪郭までの平均距離を双方向で平均する（画像の一辺比）。"""
    import cv2

    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("同じ大きさの正方形の字形画像を指定してください。")

    def edge(img):
        mask = (img > 0).astype(np.uint8)
        inside = cv2.erode(mask, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return mask != inside

    u, v = edge(a), edge(b)
    if not u.any() or not v.any():
        return float(u.any() != v.any())

    def distance(x, y):
        dt = cv2.distanceTransform((~y).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return float(dt[x].mean())

    return (distance(u, v) + distance(v, u)) / (2 * len(a))


def holdout(project: Project, count: int = 9, seed: int = 0, include_width: bool = False) -> dict:
    """ベースを固定して手本の一部を取り置き、残りの字だけで癖を推定し直す。"""
    from .features import normalize_shape

    if not project.base:
        raise ValueError("ベースを指定したプロジェクトが必要です。")
    chars = sorted(c for c in project.glyphs if has_glyph(project.base, c))
    if not 0 < count < len(chars):
        raise ValueError("評価字数は 1 以上、利用できる手本の字数未満にしてください。")
    test = "".join(sorted(np.random.default_rng(seed).choice(chars, count, replace=False)))
    train = {c: project.glyphs[c] for c in chars if c not in test}
    result = {"seed": seed, "train": len(train), "test": test, "base": project.base.label}

    def normalized(image):
        return normalize_shape(image, 192) >= .5

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        p = Project(Path(d), glyphs=train, base=project.base, charset=test, family_name="KuseHoldout",
                    sidebearings={c: project.sidebearings[c] for c in train if c in project.sidebearings},
                    per_char_blend=project.per_char_blend)
        p.analyze()
        result["profile"] = p.direction_profile()
        for mode, stats in (("normal", None), ("directional", result["profile"])):
            output = p.build(Path(d) / f"{mode}.ttf", directions=stats, direction_width=include_width)
            face = list_faces(output)[0]
            scores = []
            for ch in test:
                a = normalized(project.glyphs[ch])
                b = normalized(render_glyph(face, ch))
                scores.append((_iou(a, b), contour_distance(a, b)))
            iou, chamfer = np.mean(scores, axis=0)
            result[mode] = {"iou": float(iou), "chamfer": float(chamfer)}
    return result
