"""日本の標準的な書き方（教科書体の筆順・画の種類・書く向き）。

フォントの輪郭からは、画をどちらの端から書いたかがわからない。たとえば「ン」の 2 画目と
「ソ」の 2 画目はほぼ同じ向きの線だが、ンは左下から右上へ払い上げ、ソは右上から左下へ払う。
ここではひらがな・カタカナ・数字について、筆順どおりに画の種類を持ち、次のことに使う。

- 字ごとの傾き・右上がりを測ってよい字かどうか（縦画・横画のない字では測った値に意味がない）
- 離れた画（ン・シ・ツ・ハなど）の向きを手本に合わせて回すときの、書き始めの端と向きの許容範囲

画の種類（向きは画像座標で右 0 度・下 90 度、書く向き）:
    H 横（→）  V 縦（↓）  P 左払い（↙）  N 右払い・斜めの画（↘）
    T 右上への払い上げ（↗）  D 点（↘）  C 折れ・曲がり・結びを含む画  X 決めない
終筆: t とめ  h はね  r はらい  ? 決めない（参考情報。変形には使わない）

漢字は網羅できないので持たない（字ごとの判断は features の幾何的な判定に任せる）。
"""
from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import numpy as np

# 画の種類ごとの書く向き（度）と、その種類とみなす向きの範囲
KIND_ANGLE = {"H": (0, -30, 30), "V": (90, 55, 125), "P": (135, 95, 175), "N": (45, 10, 80),
              "T": (-35, -75, -5), "D": (45, 0, 85)}
ROTATABLE = set(KIND_ANGLE)

_TABLE = {
    # ひらがな
    "あ": "Ht Vt Cr", "い": "Vh C?", "う": "Dt Cr", "え": "Dt Ct", "お": "Ht C? Dt",
    "か": "Ch Pr Dt", "き": "Ht Ht Vt C?", "く": "Ct", "け": "Vh Ht Pr", "こ": "Hh Ht",
    "さ": "Ht V? Ct", "し": "Cr", "す": "Ht Cr", "せ": "Ht Vh Ct", "そ": "C?",
    "た": "Ht Pr H? Ct", "ち": "Ht C?", "つ": "Cr", "て": "C?", "と": "Vt Ct",
    "な": "Ht Pr Dt C?", "に": "Vh H? Ht", "ぬ": "Nt C?", "ね": "Vt C?", "の": "Cr",
    "は": "Vh Ht C?", "ひ": "C?", "ふ": "Dt Ch X? Dt", "へ": "Ct", "ほ": "Vh Ht Ht C?",
    "ま": "Ht Ht C?", "み": "C? Pr", "む": "Ht Ch Dt", "め": "Nt C?", "も": "Ch Ht Ht",
    "や": "Ch Dt Vt", "ゆ": "C? Pr", "よ": "Ht C?",
    "ら": "Dt Cr", "り": "Ch Pr", "る": "C?", "れ": "Vt C?", "ろ": "Cr",
    "わ": "Vt C?", "を": "Ht C? C?", "ん": "C?",
    # カタカナ
    "ア": "C? Pr", "イ": "Pr Vt", "ウ": "Dt Vt Cr", "エ": "Ht Vt Ht", "オ": "Ht Vh Pr",
    "カ": "Ch Pr", "キ": "Ht Ht Vt", "ク": "Pr Cr", "ケ": "Pr Ht Pr", "コ": "Ct Ht",
    "サ": "Ht Vt Pr", "シ": "Dt Dt Tr", "ス": "Cr Nt", "セ": "Ch Ct", "ソ": "Dt Pr",
    "タ": "Pr Cr Dt", "チ": "Pr Ht Pr", "ツ": "Dt Dt Pr", "テ": "Ht Ht Pr", "ト": "Vt Dt",
    "ナ": "Ht Pr", "ニ": "Ht Ht", "ヌ": "Cr Dt", "ネ": "Dt Cr Vt Dt", "ノ": "Pr",
    "ハ": "Pr Nt", "ヒ": "Ht Ct", "フ": "Cr", "ヘ": "Ct", "ホ": "Ht Vh Pr Dt",
    "マ": "Cr Dt", "ミ": "Dt Dt Dt", "ム": "Ct Dt", "メ": "Pr Nt", "モ": "Ht Ht Ct",
    "ヤ": "Ch Vt", "ユ": "Ct Ht", "ヨ": "Ct Ht Ht",
    "ラ": "Ht Cr", "リ": "Vt Pr", "ル": "Pr Ch", "レ": "Ch", "ロ": "Vt Ct Ht",
    "ワ": "Vt Cr", "ヲ": "Ht Ct Pr", "ン": "Dt Tr",
    # 数字（日本の学校での書き方）
    "0": "C?", "1": "Vt", "2": "C?", "3": "C?", "4": "Ct Vt", "5": "Ct Ht",
    "6": "C?", "7": "C?", "8": "C?", "9": "C?",
}

# 形の似た字を取り違えないための、画ごとの向きの範囲（度）。
# ン・シは点が寝ていて最後の画が払い上げ（水平から 48 度まで）、
# ソ・ツは点が立っていて最後の画が左下へ払う（水平から 50 度以上）。
_RANGES = {
    "ン": [(0, 40), (-48, -5)],
    "シ": [(0, 40), (0, 40), (-48, -5)],
    "ソ": [(50, 85), (100, 130)],
    "ツ": [(50, 85), (50, 85), (100, 130)],
}

_SMALL = dict(zip("ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ",
                  "あいうえおつやゆよわかけアイウエオツヤユヨワカケ"))


@dataclass(frozen=True)
class Stroke:
    kind: str        # H V P N T D C X
    ending: str      # t h r ?
    lo: float = 0.0  # 向きの範囲（度）。C・X では使わない
    hi: float = 0.0

    @property
    def kind_range(self) -> tuple[float, float]:
        """画の種類として取りうる向きの範囲（割り当てに使う）。lo・hi は字ごとに狭めた範囲。"""
        return KIND_ANGLE[self.kind][1:] if self.kind in KIND_ANGLE else (0.0, 0.0)


def strokes(ch: str) -> list[Stroke] | None:
    """筆順どおりの画の並び。表にない字（漢字など）は None。"""
    ch = _SMALL.get(ch, ch)
    base, *marks = unicodedata.normalize("NFD", ch)
    code = _TABLE.get(base)
    if code is None or any(m not in "\u3099\u309a" for m in marks):
        return None
    codes = code.split() + ["Dt Dt" if m == "\u3099" else "Ct" for m in marks]
    codes = " ".join(codes).split()
    ranges = _RANGES.get(base, [])
    out = []
    for i, c in enumerate(codes):
        kind, ending = c[0], c[1]
        lo, hi = ranges[i] if i < len(ranges) else KIND_ANGLE.get(kind, (0, 0, 0))[1:]
        out.append(Stroke(kind, ending, lo, hi))
    return out


def slant_measurable(ch: str) -> bool | None:
    """字ごとの傾きを測ってよいか。縦画（または縦を含みうる折れ・曲がり）が無い字は測らない。

    表にない字は None（呼び出し側の幾何的な判定に任せる）。
    """
    s = strokes(ch)
    return None if s is None else any(k.kind in "VCX" for k in s)


def rise_measurable(ch: str) -> bool | None:
    """字ごとの右上がりを測ってよいか。横画（または横を含みうる画）が無い字は測らない。"""
    s = strokes(ch)
    return None if s is None else any(k.kind in "HCX" for k in s)


# ---- 離れた画の向き -------------------------------------------------------------------------

MIN_ELONGATION = 1.8   # 長辺 / 短辺 がこれ未満の塊は向きが定まらないので回さない
MAX_TURN_DEG = 30.0    # 一度に回す角度の上限
MATCH_DIST = 0.3       # 手本とベースの画を対応づける重心の距離の上限（字面の大きさ比）


@dataclass
class Part:
    """1 つの画（離れた塊）。座標は字面の外接矩形を 0〜1 にした画像座標（y 下向き）。"""
    cx: float
    cy: float
    angle: float       # 主軸の向き（度, 向きは問わない -90〜90）
    elongation: float
    area: float


def _orientation(mu20: float, mu02: float, mu11: float) -> tuple[float, float]:
    angle = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))
    common = math.hypot(mu20 - mu02, 2 * mu11)
    l1, l2 = (mu20 + mu02 + common) / 2, (mu20 + mu02 - common) / 2
    return angle, math.sqrt(l1 / l2) if l2 > 1e-12 else float("inf")


def image_parts(binary: np.ndarray) -> list[Part]:
    """二値画像の離れた塊ごとの重心・向き。ごく小さな塊（ごみ）は除く。"""
    import cv2

    mask = (binary > 127).astype(np.uint8)
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return []
    x0, y0 = xs.min(), ys.min()
    w, h = max(xs.max() - x0, 1), max(ys.max() - y0, 1)
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    total = mask.sum()
    parts = []
    for i in range(1, n):
        comp = (labels == i).astype(np.uint8)
        m = cv2.moments(comp, binaryImage=True)
        if m["m00"] < total * 0.01:
            continue
        angle, elong = _orientation(m["mu20"] / m["m00"], m["mu02"] / m["m00"], m["mu11"] / m["m00"])
        parts.append(Part((m["m10"] / m["m00"] - x0) / w, (m["m01"] / m["m00"] - y0) / h, angle, elong,
                          m["m00"] / total))
    return parts


def _path_parts(path) -> list[tuple[object, Part]] | None:
    """輪郭ごとの塊。穴（内側の輪郭）がある字は対象外として None。"""
    from fontTools.pens.statisticsPen import StatisticsPen

    contours = list(path.contours)
    if not contours:
        return None
    x0, y0, x1, y1 = path.bounds
    w, h = max(x1 - x0, 1), max(y1 - y0, 1)
    stats = []
    for c in contours:
        pen = StatisticsPen()
        c.draw(pen)
        stats.append(pen)
    total = sum(abs(p.area) for p in stats)
    sign = np.sign(sum(p.area for p in stats))
    if total <= 0 or any(np.sign(p.area) != sign for p in stats):
        return None
    out = []
    for c, p in zip(contours, stats):
        # フォント座標は y 上向きなので、画像座標の向きに直す
        angle, elong = _orientation(p.varianceX, p.varianceY, -p.covariance)
        out.append((c, Part((p.meanX - x0) / w, (y1 - p.meanY) / h, angle, elong, abs(p.area) / total)))
    return out


def _orient(angle: float, lo: float, hi: float) -> float | None:
    """向きを問わない角度を、範囲 lo〜hi に入る書く向きに直す。入らなければ None。"""
    for a in (angle, angle + 180, angle - 180):
        if lo <= a <= hi:
            return a
    return None


def _assign(parts: list[Part], kinds: list[Stroke]) -> list[int] | None:
    """塊に画を割り当てる（塊 i → 画 assign[i]）。向きの範囲に合う割り当てが一つに決まるときだけ返す。"""
    from itertools import permutations

    best, best_score, ties = None, -1, 0
    for perm in permutations(range(len(kinds))):
        ok = all(kinds[j].kind in ROTATABLE and _orient(p.angle, *kinds[j].kind_range) is not None
                 for p, j in zip(parts, perm))
        if not ok:
            continue
        # 点は小さい塊に割り当てる
        score = sum((kinds[j].kind == "D") == (p.area < 0.25) for p, j in zip(parts, perm))
        if score > best_score:
            best, best_score, ties = list(perm), score, 0
        elif score == best_score and [kinds[j].kind for j in perm] != [kinds[j].kind for j in best]:
            ties += 1
    return None if best is None or ties else best


def measure_parts(ch: str, binary: np.ndarray) -> list[list[float]] | None:
    """手本の離れた画ごとの [重心 x, 重心 y, 書く向き(度)]。画の並びは筆順。

    表にある字で、塊の数が画数と同じで、どの画も回せる種類のときだけ測る。
    """
    kinds = strokes(ch)
    if kinds is None or not all(k.kind in ROTATABLE for k in kinds):
        return None
    parts = image_parts(binary)
    if len(parts) != len(kinds):
        return None
    assign = _assign(parts, kinds)
    if assign is None:
        return None
    out: list = [None] * len(kinds)
    for p, j in zip(parts, assign):
        if p.elongation < MIN_ELONGATION:
            out[j] = [p.cx, p.cy, None]
        else:
            out[j] = [p.cx, p.cy, _orient(p.angle, *kinds[j].kind_range)]
    return out


def _rotate_about(contour, origin: tuple[float, float], deg: float):
    """輪郭を origin を中心に画像座標の向きで deg 度回す（フォント座標では逆回り）。"""
    import pathops
    from fontTools.pens.transformPen import TransformPen
    from fontTools.misc.transform import Transform

    ox, oy = origin
    t = Transform().translate(ox, oy).rotate(math.radians(-deg)).translate(-ox, -oy)
    out = pathops.Path()
    contour.draw(TransformPen(out.getPen(), t))
    return out


def _start_point(contour, angle: float) -> tuple[float, float]:
    """書く向き angle（画像座標）で見た、画の書き始めの端（向きと逆側の最も遠い点）。"""
    pts = np.array([p for p in contour.points], dtype=float)
    # 画像座標の向きをフォント座標（y 上向き）に直す
    d = np.array([math.cos(math.radians(angle)), -math.sin(math.radians(angle))])
    proj = pts @ d
    near = pts[proj <= proj.min() + 0.15 * (proj.max() - proj.min())]
    return tuple(near.mean(axis=0))


def align_parts(path, ch: str, target: list | None, strength: float = 1.0):
    """離れた画の向きを、手本（target）に合わせて書き始めの端を中心に回す。

    手本がなくても、標準の向きの範囲（_RANGES など）を外れた画は範囲内に戻す。
    これで、たとえば「ン」の最後の画がソの払いのように立ってしまうのを防ぐ。
    対象にならない字（表にない・画が離れていない・穴がある）は path をそのまま返す。
    """
    import pathops

    kinds = strokes(ch)
    if kinds is None or not all(k.kind in ROTATABLE for k in kinds):
        return path
    pp = _path_parts(path)
    if pp is None or len(pp) != len(kinds):
        return path
    parts = [p for _, p in pp]
    assign = _assign(parts, kinds)
    if assign is None:
        return path
    targets: dict[int, float] = {}
    if target is not None and len(target) == len(kinds):
        # 同じ種類の画（シの 2 つの点など）は割り当てが入れ替わりうるので、
        # 同じ種類の手本の画のうち重心が最も近いものと対応づける
        for (c, p), j in zip(pp, assign):
            near = [(math.hypot(t[0] - p.cx, t[1] - p.cy), t[2]) for jj, t in enumerate(target)
                    if t is not None and t[2] is not None and kinds[jj].kind == kinds[j].kind]
            if near and min(near)[0] <= MATCH_DIST:
                targets[j] = min(near)[1]
    out = pathops.Path()
    changed = False
    for (c, p), j in zip(pp, assign):
        k = kinds[j]
        current = _orient(p.angle, *k.kind_range)
        if p.elongation < MIN_ELONGATION or current is None:
            out.addPath(c)
            continue
        goal = current
        if j in targets:
            goal = current + (targets[j] - current) * strength
        goal = min(max(goal, k.lo), k.hi)
        turn = max(-MAX_TURN_DEG, min(MAX_TURN_DEG, goal - current))
        if abs(turn) < 0.5:
            out.addPath(c)
            continue
        out.addPath(_rotate_about(c, _start_point(c, current), turn))
        changed = True
    if not changed:
        return path
    try:
        out.simplify(fix_winding=True)
    except pathops.PathOpsError:
        return path
    return out
