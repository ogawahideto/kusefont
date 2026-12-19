"""手書きに合うベースフォントを候補の中から選ぶ。

2 段階で選ぶ:

1. 静的特徴で絞り込む（rank_fonts）
   線幅・線幅の抑揚（明朝/ゴシック）・角の鋭さ（丸ゴシック/角ゴシック）・縦横比・形状の類似度で
   候補全体を並べる。軽いので数十フェイスでも数秒。
2. 実際に変形してみて決める（choose_base）
   上位の候補それぞれに癖を推定・適用して記入シートの字だけのフォントを作り、
   書き手の字形にどれだけ近づいたかで決める（analysis-by-synthesis）。
   「変形前に似ている」フォントが「変形後に一番近い」とは限らないため。
   例えば細い手書きに太いフォントを選ぶと、細らせる変形で形が崩れやすい。

形状の類似度は ai.embedding（ONNX があれば NN、なければ HOG）を使う。
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import fonts
from .ai import embedding
from .features import corner_score, measure

MATCH_WEIGHTS = {"stroke_width": 3.0, "stroke_contrast": 2.0, "corner": 1.5, "aspect": 1.0, "shape": 2.0}
MAX_PROBE_CHARS = 40


@dataclass
class MatchResult:
    face: fonts.FontFace
    score: float              # 小さいほど近い（静的特徴）
    breakdown: dict[str, float]
    synth_score: float | None = None   # 変形後の近さ（小さいほど近い）。2 段階目を通ったものだけ
    synth_breakdown: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"face": self.face.to_dict(), "score": self.score, "breakdown": self.breakdown,
                "synth_score": self.synth_score, "synth_breakdown": self.synth_breakdown}


def _probe_chars(user_glyphs: dict[str, np.ndarray], n: int = MAX_PROBE_CHARS) -> list[str]:
    """字種が偏らないよう、書いた字から等間隔に選ぶ。"""
    chars = list(user_glyphs)
    if len(chars) <= n:
        return chars
    idx = np.linspace(0, len(chars) - 1, n).round().astype(int)
    return [chars[i] for i in idx]


def _profile(imgs: list[np.ndarray]) -> dict[str, float]:
    ms = [(i, m) for i, m in ((i, measure(i)) for i in imgs) if m is not None]
    corners = []
    for img, m in ms:
        r = int(round(0.35 * m.stroke_width * img.shape[0]))
        if r >= 2:
            corners.append(corner_score(img, r))
    return {
        "stroke_width": float(np.median([m.stroke_width for _, m in ms])),
        "stroke_contrast": float(np.median([m.stroke_contrast for _, m in ms])),
        "corner": float(np.median(corners)) if corners else 0.0,
        "aspect": float(np.median([m.width / max(m.height, 1e-6) for _, m in ms])),
    }


def rank_fonts(user_glyphs: dict[str, np.ndarray], candidates: list[fonts.FontFace],
               top_k: int = 5) -> list[MatchResult]:
    """1 段階目：静的特徴で候補を並べる。"""
    chars = _probe_chars(user_glyphs)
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
            "corner": abs(u_prof["corner"] - f_prof["corner"]) / 1.0,
            "aspect": abs(np.log(u_prof["aspect"] / f_prof["aspect"])) / 0.1,
            "shape": shape_dist / 0.1,
        }
        score = sum(MATCH_WEIGHTS[k] * v for k, v in bd.items()) / sum(MATCH_WEIGHTS.values())
        results.append(MatchResult(face, float(score), {k: float(v) for k, v in bd.items()}))
    results.sort(key=lambda r: r.score)
    return results[:top_k]


def synth_similarity(user_glyphs: dict[str, np.ndarray], face: fonts.FontFace) -> dict[str, float]:
    """書き手の字形と、フォントで描いた同じ字の近さ（形状距離と重なり率）。"""
    chars = [c for c in user_glyphs if fonts.has_glyph(face, c)]
    u = [user_glyphs[c] for c in chars]
    f = [fonts.render_glyph(face, c, u[0].shape[0]) for c in chars]
    shape = float(1 - np.mean(np.sum(embedding.embed(u) * embedding.embed(f), axis=1)))
    ious = [float(((a > 0) & (b > 0)).sum() / max(((a > 0) | (b > 0)).sum(), 1)) for a, b in zip(u, f)]
    return {"shape": shape, "iou": float(np.mean(ious))}


SYNTH_PROBE_CHARS = 60


def choose_base(user_glyphs: dict[str, np.ndarray], candidates: list[fonts.FontFace],
                sidebearings: dict[str, float] | None = None, shortlist: int | None = None,
                progress: Callable[[int, int], None] | None = None) -> list[MatchResult]:
    """2 段階目まで行い、変形後に書き手に最も近くなる順に返す。

    shortlist=None なら全候補を変形して比べる（1 段階目の順位は変形後の結果をあまり予測できないため。
    docs/ROADMAP.md の検証結果を参照）。速度のため、比べる字は書いた字から等間隔に SYNTH_PROBE_CHARS 字選ぶ。
    """
    from .builder import build_font
    from .style import estimate_style

    ranked = rank_fonts(user_glyphs, candidates, top_k=shortlist or len(candidates))
    probe = {c: user_glyphs[c] for c in _probe_chars(user_glyphs, SYNTH_PROBE_CHARS)}
    sb = {c: v for c, v in (sidebearings or {}).items() if c in probe} or None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for i, r in enumerate(ranked):
            chars = "".join(c for c in probe if fonts.has_glyph(r.face, c))
            est = estimate_style({c: probe[c] for c in chars}, r.face, sb, with_strokes=False)
            # 記入枠の座標で書き手の字と重ねて比べるので、全角の大きさをベースに揃える補正はかけない
            est.size_reference = 1.0
            out = build_font(r.face, est, Path(d) / f"cand{i}.ttf", f"KuseCandidate{i}", charset=chars)
            sim = synth_similarity(probe, fonts.list_faces(out)[0])
            # 形状距離（0.2〜0.45 程度）と 1 − 重なり率（0.5〜0.7 程度）を同じくらいの重みで足す
            r.synth_breakdown = sim
            r.synth_score = sim["shape"] + 0.5 * (1 - sim["iou"])
            if progress:
                progress(i + 1, len(ranked))
    ranked.sort(key=lambda r: r.synth_score)
    return ranked
