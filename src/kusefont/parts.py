"""漢字を部品（偏・旁、冠・脚）に分け、同じ形の部品を見つける（NEXT_STEPS の C、部品単位の伝播）。

外部の部首データは使わず、ベースフォントの字形そのものから推定する。
- 分け方：字の画像の縦・横の投影で、インクがほとんど無い「すき間」の列（行）を探し、そこで 2 つに分ける。
  画が少し接していても分ける。部品ごとの変位は境目で滑らかにつなぐので（apply_part_fields）、字は裂けない。
  すき間のない字（口・国・永など）は分けない。
- 書いた字はまるごとでも部品として使う（「木」→「村」の木偏、「日」→「明」の日偏）。
- 照合：部品を外接矩形で 32×32 に正規化し、ぼかした画像の重なりで比べる。
  同じフォントの同じ部品（「語」と「話」の言偏）はほぼ同じ形なので、重なりが高くなる。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

NORM = 32            # 照合用に部品を正規化する大きさ（画素）
MIN_GAP = 2          # すき間とみなす連続した列（行）の数（記入枠 192 画素のとき）
GAP_INK = 0.04       # 列（行）のインクが、最も多い列のこの割合以下ならすき間とみなす
SPLIT_RANGE = (0.2, 0.8)  # すき間を探す範囲（字の外接矩形に対する位置）
MIN_SHARE = 0.12     # 分けた片側のインクが全体のこれ未満なら分けない（点だけの部品など）
MATCH = 0.7          # 同じ部品とみなす重なり（ぼかした正規化画像の IoU）。下げると形が似ているだけの部品（己と巳）も拾う
ASPECT_TOL = 1.45    # 同じ部品とみなす縦横比の違いの上限（倍）


@dataclass
class Part:
    side: str                      # "left" "right" "top" "bottom"、書いた字まるごとは "whole"
    box: tuple[int, int, int, int]  # 画像座標の外接矩形 (x0, y0, x1, y1)
    norm: np.ndarray               # NORM×NORM の正規化画像（0/1 の float32、ぼかし済み）
    split: float                   # 分けた位置（画像座標。縦に分けたなら x、横なら y）


def _bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _normalize(mask: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = mask[y0:y1, x0:x1].astype(np.float32)
    img = cv2.resize(crop, (NORM, NORM), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def _gap(profile: np.ndarray, lo: int, hi: int) -> tuple[int, int, float] | None:
    """profile[lo:hi] の中で、インクの少ない列が MIN_GAP 以上続く区間のうち、
    最もインクが少なく長いもの (始め, 終わり, 区間内の最大インク比)。"""
    limit = GAP_INK * profile.max()
    best, run = None, None
    for i in range(lo, hi):
        if profile[i] <= limit:
            run = (run[0], i + 1) if run else (i, i + 1)
            if run[1] - run[0] >= MIN_GAP and (best is None or run[1] - run[0] > best[1] - best[0]):
                best = run
        else:
            run = None
    if best is None:
        return None
    return best[0], best[1], float(profile[best[0]:best[1]].max() / max(profile.max(), 1))


def split(binary: np.ndarray) -> list[Part]:
    """字の画像（インク 255）を、すき間で 2 つの部品に分ける。分けられなければ空リスト。"""
    mask = binary > 127
    if mask.sum() < 20:
        return []
    x0, y0, x1, y1 = _bbox(mask)
    w, h = x1 - x0, y1 - y0
    found = []
    for axis, (a0, length) in ((0, (x0, w)), (1, (y0, h))):
        profile = mask.sum(axis=axis)  # axis=0 → 列ごと（縦に分ける）
        lo, hi = a0 + int(length * SPLIT_RANGE[0]), a0 + int(length * SPLIT_RANGE[1])
        g = _gap(profile, lo, hi)
        if g is None:
            continue
        cut = (g[0] + g[1]) // 2
        first = mask.copy()
        second = mask.copy()
        if axis == 0:
            first[:, cut:] = False
            second[:, :cut] = False
        else:
            first[cut:, :] = False
            second[:cut, :] = False
        total = mask.sum()
        if min(first.sum(), second.sum()) < MIN_SHARE * total:
            continue
        # 完全なすき間を優先し、次に長いすき間
        found.append(((g[2] == 0, g[1] - g[0]), axis, cut, first, second))
    if not found:
        return []
    _, axis, cut, first, second = max(found, key=lambda f: f[0])
    names = ("left", "right") if axis == 0 else ("top", "bottom")
    parts = []
    for name, m in zip(names, (first, second)):
        box = _bbox(m)
        parts.append(Part(name, box, _normalize(m, box), float(cut)))
    return parts


def whole(binary: np.ndarray) -> Part | None:
    """字まるごとを部品として扱う（書いた字を、他の字の偏・旁などの手本にするため）。"""
    mask = binary > 127
    if mask.sum() < 20:
        return None
    box = _bbox(mask)
    return Part("whole", box, _normalize(mask, box), 0.0)


def similarity(a: Part, b: Part) -> float:
    """部品どうしの形の近さ（0〜1）。縦横比が大きく違えば 0。
    字まるごとと部品を比べるときは、偏になると幅が詰まるので縦横比は見ない。"""
    ra = (a.box[2] - a.box[0]) / max(a.box[3] - a.box[1], 1)
    rb = (b.box[2] - b.box[0]) / max(b.box[3] - b.box[1], 1)
    if "whole" not in (a.side, b.side) and max(ra, rb) / max(min(ra, rb), 1e-6) > ASPECT_TOL:
        return 0.0
    p, q = a.norm > 0.3, b.norm > 0.3
    union = (p | q).sum()
    return float((p & q).sum() / union) if union else 0.0


def find_match(part: Part, library: list[tuple[str, Part]]) -> tuple[str, Part, float] | None:
    """library（書いた字の部品）から、同じ位置（偏なら偏）で最も近い部品を探す。"""
    best = None
    for ch, cand in library:
        if cand.side != part.side and cand.side != "whole":
            continue
        s = similarity(part, cand)
        if s >= MATCH and (best is None or s > best[2]):
            best = (ch, cand, s)
    return best


# --- 書いた字の部品のずれを記録し、書いていない字の同じ部品に当てる ---------------------

BLEND = 0.04         # 部品の境目で変位をつなぐ幅（記入枠の一辺比）

# 直近の build で部品のずれを当てた字 → 手本にした書いた字（確認用）
APPLIED: dict[str, str] = {}
FIELD_LIMIT = 0.12   # 部品の変位の上限（部品の外接矩形比）


def library(chars, base) -> list[tuple[str, Part]]:
    """書いた漢字の部品（分けた部品と字まるごと）。ベースの字形から作る。"""
    from .fonts import render_glyph
    out = []
    for ch in chars:
        img = render_glyph(base, ch)
        out += [(ch, q) for q in split(img)]
        w = whole(img)
        if w is not None:
            out.append((ch, w))
    return out


def part_fields(glyphs: dict[str, np.ndarray], base) -> dict[str, list]:
    """書いた漢字の部品ごとのずれ（「字|位置」→ 格子 GRID×GRID×2、部品の外接矩形比）。

    字全体の位置と縦横の倍率で説明できる分は除いてある（warp.char_residual）。回転は残す。
    残りには、部品の中の形の癖と、字の中での部品の位置・大きさの癖が入る。
    """
    from . import warp
    from .fonts import render_glyph
    from .scripts import script_of

    out = {}
    for ch, img in glyphs.items():
        if script_of(ch) != "kanji":
            continue
        got = warp.char_residual(render_glyph(base, ch), img, keep_rotation=True)
        if got is None:
            continue
        xs, ys, r = got
        for c, part in library([ch], base):
            x0, y0, x1, y1 = part.box
            inside = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
            if inside.sum() < 20:
                continue
            val, W = warp.grid_field(xs[inside], ys[inside], r[inside], part.box)
            m = val / np.maximum(W, 1e-9)[..., None]
            m *= np.clip(W / 0.3, 0, 1)[..., None]  # インクの来ない格子点は 0 に寄せる
            out[f"{ch}|{part.side}"] = np.clip(m, -FIELD_LIMIT, FIELD_LIMIT).round(5).tolist()
    return out


def plan(ch: str, base, lib: list[tuple[str, Part]], fields: dict[str, list]):
    """書いていない字 ch の部品のうち、書いた字の部品と同じ形のものと、その変位場。

    [(部品, 変位場の格子, 手本の字)] を返す。一致する部品がなければ空。
    """
    from .fonts import render_glyph

    out = []
    for part in split(render_glyph(base, ch)):
        m = find_match(part, lib)
        if m is None:
            continue
        src, cand, _ = m
        f = fields.get(f"{src}|{cand.side}")
        if f is not None:
            out.append((part, np.asarray(f, np.float32), src))
    return out


def apply_part_fields(path, frame, matches, strength: float, px: int):
    """部品ごとの変位場を、ベースの輪郭（変形前、フォント座標）に当てる。崩れたら path を返す。

    点は分けた位置（すき間の中央）のどちら側かで部品を決め、境目の前後 BLEND では
    両側の変位を滑らかに混ぜる（一致しなかった側の変位は 0）。
    """
    import pathops
    from .config import BASELINE_RATIO
    from .transform import MappedPen
    from . import warp as _warp
    from .warp import _sample

    if strength <= 0 or not matches or len(path) == 0:
        return path
    # フォントの輪郭は重なりを含むことがあるので、面積を比べる前に整理しておく
    src = pathops.Path(path)
    try:
        src.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return path
    s = px / frame.upm
    first = matches[0][0]
    vertical = first.side in ("left", "right")
    cut = first.split
    ramp = BLEND * px
    fine = [(part, cv2.resize(f, (64, 64), interpolation=cv2.INTER_CUBIC)) for part, f, _ in matches]

    class PartPen(MappedPen):
        def _m(self, pt):
            u = px / 2 + (pt[0] - frame.advance / 2) * s
            v = px * BASELINE_RATIO - pt[1] * s
            t = ((u if vertical else v) - cut) / ramp  # 負なら左（上）側
            w_second = float(np.clip(0.5 + t / 2, 0, 1))
            dx = dy = 0.0
            for part, f in fine:
                wgt = w_second if part.side in ("right", "bottom") else 1 - w_second
                if wgt <= 0:
                    continue
                x0, y0, x1, y1 = part.box
                bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
                d = _sample(f, (u - x0) / bw * 64 - 0.5, (v - y0) / bh * 64 - 0.5)
                dx += wgt * float(d[0]) * bw
                dy += wgt * float(d[1]) * bh
            return (pt[0] + strength * dx / s, pt[1] - strength * dy / s)

    out = pathops.Path()
    src.draw(_warp._pen(PartPen(out.getPen()), _warp.SUBDIVIDE * frame.upm))
    try:
        out.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return path
    if not 0.8 < abs(out.area) / max(abs(src.area), 1) < 1.25:
        return path
    return out
