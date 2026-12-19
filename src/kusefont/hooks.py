"""スマホで書いた字の終筆を、対応するベースの終点にだけ反映する試験機能。"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pathops

from .config import BASELINE_RATIO
from .fonts import render_glyph
from .phone import analyze_phone
from .strokes import HANE, HARAI, TOME, KIND_LABELS, detect_endpoints
from .transform import MappedPen


class _TipPen(MappedPen):
    def __init__(self, pen, center, delta, radius):
        super().__init__(pen)
        self.center, self.delta, self.radius = center, delta, radius

    def _m(self, pt):
        # 中心と境界の両方で傾きが 0 になる重み。付け根は動かさない。
        # 内側 4 割は同じだけ動かし、線端の形を保つ。
        t = np.clip((np.linalg.norm(pt - self.center) / self.radius - .4) / .6, 0., 1.)
        return tuple(pt + self.delta * (1 - t)**2 * (1 + 2*t))


def warp_tip(path, center, delta, radius, strength=1.):
    """移動を半径の 1/4 以下に制限し、輪郭数・面積が崩れたら半分で再試行する。"""
    if radius <= 0 or strength <= 0 or np.linalg.norm(delta) < 0.5:
        return path
    delta = delta * min(1., radius / (4 * np.linalg.norm(delta))) * min(strength, 1.)
    # transform_path で重なりを解消済み。再度の簡略化で別の画を変えない。
    original = path
    for scale in (1., .5):
        moved = pathops.Path()
        try:
            original.draw(_TipPen(moved.getPen(), center, delta * scale, radius))
            if moved.points == original.points:
                return path
            checked = pathops.Path(moved)
            checked.simplify(fix_winding=True, clockwise=True)
            if (len(checked) == len(original) and
                    abs(checked.area - original.area) < abs(original.area) * 0.05 and
                    abs(checked.area - moved.area) < max(1., abs(moved.area) * 1e-5)):
                return moved
        except pathops.PathOpsError:
            continue
    return path


@dataclass
class PhoneEndings:
    """字ごとの候補は JSON 化可能な [種類, 終点, 方向ベクトル] だけを保持する。"""
    targets: dict = field(default_factory=dict)
    applied: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, source: Path, *, hooks_only=False):
        traces = {}
        report = analyze_phone(source, traces=traces)
        obj = cls()
        for row in report["strokes"]:
            kind = row["kind"]
            vector = row["hook_vector"] if kind == HANE else row["end_vector"]
            if vector is None or (hooks_only and kind != HANE):
                continue
            ch = row["char"]
            tip = traces[ch, row["stroke"]][-1][:2]
            obj.targets.setdefault(ch, []).append([kind, tip, vector])
        return obj

    def summary(self):
        parts = [f"{KIND_LABELS[k]} {' '.join(c for c, ks in self.applied.items() if k in ks)}"
                 for k in (HANE, HARAI, TOME) if any(k in ks for ks in self.applied.values())]
        return "終筆を調整した字　" + ("、".join(parts) or "なし")

    def apply(self, ch, path, base, frame, reference, strength, affine):
        if strength <= 0 or reference <= 0:
            return path
        ends = detect_endpoints(render_glyph(base, ch))[0]
        pairs = []
        for kind, pt, vec in self.targets.get(ch, []):
            hook = kind == HANE
            tip = .5 + (np.array(pt, float) - .5) / reference
            vector = np.array(vec, float) / reference
            matches = []
            for e in ends:
                if e.kind != kind or np.linalg.norm(tip - (e.x, e.y)) > (.18 if hook else .12):
                    continue
                direction = e.hook_vector if hook else e.end_vector
                if direction is None or (hook and e.hook_len <= e.body_width):
                    continue
                v = np.array(direction)
                length = np.linalg.norm(v)
                # はねは 45 度、直線に近い終筆は 30 度まで。線幅は推測しない。
                if v @ vector <= np.cos(np.deg2rad(45 if hook else 30)) * length * np.linalg.norm(vector):
                    continue
                if hook:
                    delta = vector - v
                    radius = min(.12, .8 * length)
                else:
                    # 終端の向きだけを寄せる。速度を長さや筆圧に変換しない。
                    delta = vector * (length / np.linalg.norm(vector)) - v
                    radius = .08
                matches.append((e, delta, radius))
            if len(matches) == 1:
                pairs.extend(matches)

        for e, delta, radius in pairs:
            # 複数の画が同じ終点を指す、または動かす範囲が重なる場合は保留。
            if sum(np.hypot(e.x - f.x, e.y - f.y) < radius + r for f, _, r in pairs) != 1:
                continue
            center = np.array([frame.advance / 2 + (e.x - .5) * frame.upm,
                               (BASELINE_RATIO - e.y) * frame.upm])
            center = np.array(affine.transformPoint(center))
            offset = np.array(affine.transformVector(delta * [frame.upm, -frame.upm]))
            result = warp_tip(path, center, offset, radius * frame.upm, strength)
            if result is not path:
                self.applied.setdefault(ch, []).append(e.kind)
                path = result
        return path
