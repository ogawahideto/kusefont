"""四角（口・日・田など）を台形に書く癖。

四角を長方形に書くか、下すぼみ（上の辺より下の辺が短い）の台形に書くかは、人による癖がはっきり出る。
- 測る：書いた四角の字（BOX_CHARS）で、左右の縦の辺を直線で近似し、上下の幅の差を求める。
  ベースの同じ字との差を癖とする（ベースの字形にも元から少し台形のものがあるため）。
- 当てる：ベースの輪郭のうち、画に囲まれた白い部分（口の内側など）を囲む四角い所だけを台形にする。
  囲まれた部分の外接矩形（同じ外側の輪郭に属する穴はまとめる）を中心に、
  縦の位置に比例して横幅を伸び縮みさせる。その外側では滑らかに 0 に戻す。

台形度 t は「(下の幅 − 上の幅) ÷ 平均の幅」。負なら下すぼみ、正なら上すぼみ。

四角は 2 種類に分けて測る。中が空の四角（口、呼・知の口など。囲まれた部分が 1 つ）と、
中に画のある四角（日・田・回・国。囲まれた部分が 2 つ以上）。同じ人でも、口は台形に、
日・田は長方形に近く書くことがある。
"""
from __future__ import annotations

import numpy as np

BOX_CHARS = "口日田回国目四曰"  # 台形度を測る字（外枠が四角い字）
SINGLE, MULTI = "single", "multi"  # 中が空の四角 / 中に画のある四角
ROWS = (0.15, 0.85)            # 縦の辺を測る範囲（字の高さに対する位置）。角の丸みや画のはみ出しを避ける
LIMIT = 0.35                   # 台形度の上限（絶対値）
MIN_HOLE = 0.06                # これより小さい穴（em 比、高さ・幅とも）は四角とみなさない
MARGIN = 1.5                   # 囲まれた部分の外側に、線幅のこの倍だけ広げて台形にする
FADE = 1.5                     # さらに線幅のこの倍の幅で、変形を 0 に戻す


def taper(binary: np.ndarray) -> float | None:
    """字の画像（インク 255）の外枠の台形度。左右の縦の辺を測れなければ None。"""
    mask = binary > 127
    ys = np.flatnonzero(mask.any(axis=1))
    if len(ys) < 10:
        return None
    y0, y1 = ys.min(), ys.max()
    rows = np.arange(int(y0 + (y1 - y0) * ROWS[0]), int(y0 + (y1 - y0) * ROWS[1]) + 1)
    rows = [r for r in rows if mask[r].any()]
    if len(rows) < 8:
        return None
    left = np.array([np.flatnonzero(mask[r])[0] for r in rows], float)
    right = np.array([np.flatnonzero(mask[r])[-1] for r in rows], float)
    r = np.array(rows, float)
    # 外れ値（横画が左右に突き出た行）に引っ張られないよう、中央値からのずれが大きい行を除いて直線を当てる
    def fit(x):
        keep = np.abs(x - np.median(x)) <= max(3.0, 2.5 * np.median(np.abs(x - np.median(x))))
        if keep.sum() < 6:
            return None
        return np.polyfit(r[keep], x[keep], 1)
    fl, fr = fit(left), fit(right)
    if fl is None or fr is None:
        return None
    top, bottom = r.min(), r.max()
    w_top = np.polyval(fr, top) - np.polyval(fl, top)
    w_bot = np.polyval(fr, bottom) - np.polyval(fl, bottom)
    mean = (w_top + w_bot) / 2
    if mean <= 4:
        return None
    # 測った範囲の高さを、外枠全体の高さに引き伸ばした値にする（幅の変化は高さに比例する）
    span = (bottom - top) / max(y1 - y0, 1)
    return float((w_bot - w_top) / mean / max(span, 0.3))


def _holes(img: np.ndarray, px: int) -> list[tuple[int, int, int, int]]:
    """画像の、画に囲まれた部分（穴）の外接矩形。小さい穴は除く。"""
    import cv2
    cnts, hier = cv2.findContours((img > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    for c, h in zip(cnts, hier[0]):
        if h[3] < 0:
            continue  # 外側の輪郭
        x, y, w, hh = cv2.boundingRect(c)
        if w >= MIN_HOLE * px and hh >= MIN_HOLE * px:
            out.append((x, y, x + w, y + hh))
    return out


def _single_box(img: np.ndarray) -> bool:
    """中が空の四角か（穴が 1 つで、字のほぼ全体を占める）。"""
    px = img.shape[0]
    hs = _holes(img, px)
    if len(hs) != 1:
        return False
    ys, xs = np.nonzero(img > 127)
    x0, y0, x1, y1 = hs[0]
    if (x1 - x0) < 0.45 * (xs.max() - xs.min()) or (y1 - y0) < 0.45 * (ys.max() - ys.min()):
        return False
    # 中にインクがあれば（国の玉など）中が空の四角ではない
    mx, my = (x1 - x0) // 6, (y1 - y0) // 6
    return not (img[y0 + my:y1 - my, x0 + mx:x1 - mx] > 127).any()


def _hole_masks(img: np.ndarray) -> list[tuple[tuple[float, float], float, np.ndarray]]:
    """画に囲まれた白い部分ごとの (中心, 面積, 塗りつぶした画像)。"""
    import cv2
    cnts, hier = cv2.findContours((img > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    px = img.shape[0]
    for c, h in zip(cnts, hier[0]):
        if h[3] < 0:
            continue
        x, y, w, hh = cv2.boundingRect(c)
        if w < MIN_HOLE * px or hh < MIN_HOLE * px:
            continue
        m = np.zeros(img.shape, np.uint8)
        cv2.drawContours(m, [c], -1, 255, -1)
        out.append(((x + w / 2, y + hh / 2), float(cv2.contourArea(c)), m))
    return out


CLOSE_PX = (0, 5, 9, 13)  # 手書きの四角は角が閉じていないことが多いので、少しずつ太らせて閉じる


def _find_hole(img: np.ndarray, center, area: float):
    """img の中で、center の近くにあり面積が area に近い白い部分。角が開いていれば閉じてから探す。"""
    import cv2
    for k in CLOSE_PX:
        im = img if k == 0 else cv2.morphologyEx(
            img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        near = [(np.hypot(c[0] - center[0], c[1] - center[1]), m)
                for c, a, m in _hole_masks(im) if 0.4 < a / max(area, 1) < 2.5]
        if near:
            d, m = min(near, key=lambda t: t[0])
            if d <= 0.25 * np.sqrt(area) + 0.05 * img.shape[0]:
                return m
    return None


def _samples(glyphs: dict[str, np.ndarray], base):
    """(種類, 手書きの台形度, ベースの台形度) を集める。
    中が空の四角は、外枠ではなく内側の白い部分の形で測る（隣の画や払いが外枠に混ざらない）。
    偏・旁などの口も、ベースの部品の位置を字全体の外接矩形の比で写し、近くの白い部分を探して測る。"""
    from . import parts
    from .fonts import render_glyph
    from .scripts import script_of

    for ch, user in glyphs.items():
        if script_of(ch) != "kanji":
            continue
        ref = render_glyph(base, ch)
        if ch in BOX_CHARS and not _single_box(ref):
            yield MULTI, taper(user), taper(ref)
            continue
        um, bm = user > 127, ref > 127
        if um.sum() < 20 or bm.sum() < 20:
            continue
        uy, ux = np.nonzero(um)
        by, bx = np.nonzero(bm)
        sx = (ux.max() - ux.min()) / max(bx.max() - bx.min(), 1)
        sy = (uy.max() - uy.min()) / max(by.max() - by.min(), 1)
        if ch in BOX_CHARS:
            crops = [ref]
        else:
            crops = []
            for q in parts.split(ref):
                crop = np.zeros_like(ref)
                x0, y0, x1, y1 = q.box
                crop[y0:y1, x0:x1] = ref[y0:y1, x0:x1]
                if _single_box(crop):
                    crops.append(crop)
        for crop in crops:
            bh = _hole_masks(crop)
            if len(bh) != 1:
                continue
            (bcx, bcy), barea, bmask = bh[0]
            tx, ty = ux.min() + (bcx - bx.min()) * sx, uy.min() + (bcy - by.min()) * sy
            want = barea * sx * sy
            umask = _find_hole(user, (tx, ty), want)
            if umask is not None:
                yield SINGLE, taper(umask), taper(bmask)


def measure(glyphs: dict[str, np.ndarray], base) -> dict[str, float]:
    """四角の種類ごとの台形度の癖（手書きとベースの差の中央値）。2 つ以上測れた種類だけを返す。"""
    diffs: dict[str, list] = {}
    for kind, u, b in _samples(glyphs, base):
        if u is not None and b is not None:
            diffs.setdefault(kind, []).append(u - b)
    return {k: float(np.clip(np.median(v), -LIMIT, LIMIT)) for k, v in diffs.items() if len(v) >= 2}


def _contours(path):
    """pathops の Path を輪郭ごとの点列（制御点を含む）と符号付き面積に分ける。"""
    from fontTools.pens.recordingPen import RecordingPen

    rec = RecordingPen()
    path.draw(rec)
    out, cur = [], []
    for op, args in rec.value:
        if op == "moveTo":
            cur = [args[0]]
        elif op in ("lineTo", "curveTo", "qCurveTo"):
            cur.extend(a for a in args if a is not None)
        elif op in ("closePath", "endPath"):
            if len(cur) >= 3:
                p = np.array(cur, float)
                area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
                out.append((p, area))
            cur = []
    return out


def regions(path, upm: int) -> list[tuple[float, float, float, float, int]]:
    """画に囲まれた四角い部分の外接矩形（フォント座標）と、その中の穴の数。
    同じ外側の輪郭に属する穴はまとめる（日・田は 1 つの四角で、穴が 2 つ以上）。"""
    cs = _contours(path)
    if not cs:
        return []
    # 整理済み（clockwise=True）の輪郭では、外側と穴とで面積の符号が逆になる。多い方の符号を外側とみなす
    sign = np.sign(sum(a for _, a in cs)) or 1.0
    outers = [(p, abs(a)) for p, a in cs if np.sign(a) == sign]
    holes = [p for p, a in cs if np.sign(a) == -sign]
    groups: dict[int, list] = {}
    for h in holes:
        hx0, hy0 = h.min(0)
        hx1, hy1 = h.max(0)
        if hx1 - hx0 < MIN_HOLE * upm or hy1 - hy0 < MIN_HOLE * upm:
            continue
        # 穴を囲む外側の輪郭のうち、最も小さいもの
        best = None
        for i, (o, area) in enumerate(outers):
            ox0, oy0 = o.min(0)
            ox1, oy1 = o.max(0)
            if ox0 <= hx0 and oy0 <= hy0 and ox1 >= hx1 and oy1 >= hy1 and (best is None or area < outers[best][1]):
                best = i
        if best is not None:
            groups.setdefault(best, []).append((hx0, hy0, hx1, hy1))
    out = []
    for boxes in groups.values():
        b = np.array(boxes)
        x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        n = len(boxes)
        # 穴の中に別の輪郭（国の玉など）があれば、中に画のある四角として扱う
        for o, _ in outers:
            if (o.min(0) >= (x0, y0)).all() and (o.max(0) <= (x1, y1)).all():
                n = max(n, 2)
                break
        out.append((x0, y0, x1, y1, n))
    return out


def apply(path, tapers: dict[str, float], upm: int, stroke: float, strength: float = 1.0):
    """path の四角い部分を、種類ごとの台形度（measure の結果）だけ台形にする。
    stroke は線幅（em 比）。崩れたら path を返す。"""
    import pathops
    from .transform import MappedPen, SubdividePen

    if not tapers or strength <= 0 or len(path) == 0:
        return path
    src = pathops.Path(path)
    try:
        src.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return path
    regs = [(x0, y0, x1, y1, tapers.get(SINGLE if n == 1 else MULTI, 0.0) * strength)
            for x0, y0, x1, y1, n in regions(src, upm)]
    regs = [r for r in regs if abs(r[4]) >= 1e-3]
    if not regs:
        return path
    sw = max(stroke, 0.03) * upm
    m, fade = MARGIN * sw, FADE * sw

    class TaperPen(MappedPen):
        def _m(self, pt):
            x, y = pt
            dx = 0.0
            for x0, y0, x1, y1, t in regs:
                # 窓：囲まれた部分を m だけ広げた矩形の中で 1、そこから fade の幅で 0 へ
                ex = max(x0 - m - x, 0.0, x - x1 - m)
                ey = max(y0 - m - y, 0.0, y - y1 - m)
                wgt = max(0.0, 1 - max(ex, ey) / fade)
                if wgt <= 0:
                    continue
                # 囲まれた部分（穴）の高さを基準にする。測るときも穴の形で測るので、穴の台形度がちょうど t になる。
                # フォント座標は上が正。穴の下端で幅が (1 + t/2) 倍、上端で (1 - t/2) 倍
                cx, cy, h = (x0 + x1) / 2, (y0 + y1) / 2, max(y1 - y0, 1)
                rel = (cy - y) / h
                dx += wgt * (x - cx) * t * rel
            return (x + dx, y)

    out = pathops.Path()
    src.draw(SubdividePen(TaperPen(out.getPen()), sw / 2))
    try:
        out.simplify(fix_winding=True, clockwise=True)
    except pathops.PathOpsError:
        return path
    if not 0.85 < abs(out.area) / max(abs(src.area), 1) < 1.18:
        return path
    return out
