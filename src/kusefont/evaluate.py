"""手書き風フォントを「正解」にしたベンチマーク。

手本フォント（例: Klee One）から癖を推定し、ベースフォントに適用した結果が
手本にどれだけ近づいたかを数値で測る。アルゴリズム改善の効果を確かめるために使う。

指標:
    shape_dist  形状埋め込み（HOG または ONNX）のコサイン距離。小さいほど近い
    iou         記入枠座標系で重ねたときのインクの重なり率。大きいほど近い
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .ai.embedding import embed
from .fonts import FontFace, has_glyph, list_faces, render_glyph
from .pipeline import Project


@dataclass
class BenchResult:
    target: str
    before_shape: float
    after_shape: float
    before_iou: float
    after_iou: float

    def line(self) -> str:
        return (f"{self.target:20s} 形状距離 {self.before_shape:.3f} → {self.after_shape:.3f}   "
                f"重なり {self.before_iou:.3f} → {self.after_iou:.3f}")


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    return float((a & b).sum() / max((a | b).sum(), 1))


def compare_fonts(target: FontFace, other: FontFace, chars: str) -> tuple[float, float]:
    t = [render_glyph(target, c) for c in chars]
    o = [render_glyph(other, c) for c in chars]
    shape = float(1 - np.mean(np.sum(embed(t) * embed(o), axis=1)))
    return shape, float(np.mean([_iou(a, b) for a, b in zip(t, o)]))


def bench(target: FontFace, base: FontFace, chars: str = config.TEMPLATE_CHARS,
          strength: float = 1.0, per_char_blend: float = 0.5) -> BenchResult:
    chars = "".join(c for c in chars if has_glyph(target, c) and has_glyph(base, c))
    with tempfile.TemporaryDirectory() as d:
        proj = Project(Path(d) / "proj", family_name="KuseBench", charset=chars,
                      strength=strength, per_char_blend=per_char_blend)
        proj.import_font(target, chars)
        proj.base = base
        proj.analyze()
        out = proj.build(Path(d) / "bench.ttf")
        generated = list_faces(out)[0]
        before = compare_fonts(target, base, chars)
        after = compare_fonts(target, generated, chars)
    return BenchResult(target.family, before[0], after[0], before[1], after[1])
