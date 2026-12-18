"""手書きに近いベースフォントを候補の中から選ぶ。

スコア = 静的特徴量の距離（線幅・線幅の抑揚・縦横比など）
       + 形状の類似度（ai.embedding: ONNX があれば NN、なければ HOG）
重みは MATCH_WEIGHTS で調整する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fonts
from .ai import embedding
from .features import measure

MATCH_WEIGHTS = {"stroke_width": 3.0, "stroke_contrast": 2.0, "aspect": 1.0, "shape": 2.0}
MAX_PROBE_CHARS = 40


@dataclass
class MatchResult:
    face: fonts.FontFace
    score: float              # 小さいほど近い
    breakdown: dict[str, float]

    def to_dict(self) -> dict:
        return {"face": self.face.to_dict(), "score": self.score, "breakdown": self.breakdown}


def _profile(imgs: list[np.ndarray]) -> dict[str, float]:
    ms = [m for m in (measure(i) for i in imgs) if m is not None]
    return {
        "stroke_width": float(np.median([m.stroke_width for m in ms])),
        "stroke_contrast": float(np.median([m.stroke_contrast for m in ms])),
        "aspect": float(np.median([m.width / max(m.height, 1e-6) for m in ms])),
    }


def rank_fonts(user_glyphs: dict[str, np.ndarray], candidates: list[fonts.FontFace],
               top_k: int = 5) -> list[MatchResult]:
    chars = list(user_glyphs)[:MAX_PROBE_CHARS]
    if not chars:
        return []
    u_imgs = [user_glyphs[c] for c in chars]
    u_prof = _profile(u_imgs)
    u_emb = embedding.embed(u_imgs)

    results = []
    for face in candidates:
        common = [i for i, c in enumerate(chars) if fonts.has_glyph(face, c)]
        if len(common) < max(3, len(chars) // 3):
            continue
        f_imgs = [fonts.render_glyph(face, chars[i], u_imgs[i].shape[0]) for i in common]
        f_prof = _profile(f_imgs)
        f_emb = embedding.embed(f_imgs)
        shape_dist = float(1.0 - np.mean(np.sum(u_emb[common] * f_emb, axis=1)))
        bd = {
            "stroke_width": abs(u_prof["stroke_width"] - f_prof["stroke_width"]) / 0.02,
            "stroke_contrast": abs(u_prof["stroke_contrast"] - f_prof["stroke_contrast"]) / 0.2,
            "aspect": abs(np.log(u_prof["aspect"] / f_prof["aspect"])) / 0.1,
            "shape": shape_dist / 0.1,
        }
        score = sum(MATCH_WEIGHTS[k] * v for k, v in bd.items()) / sum(MATCH_WEIGHTS.values())
        results.append(MatchResult(face, float(score), {k: float(v) for k, v in bd.items()}))
    results.sort(key=lambda r: r.score)
    return results[:top_k]
