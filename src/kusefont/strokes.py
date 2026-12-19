"""とめ・はね・はらいの検出（静的解析）。

字形画像を細線化して骨格を作り、骨格の端点（＝画の終わり）ごとに
「端に向かって線幅がどう変わるか」「端の直前で向きがどれだけ変わるか」を測って分類する。

    とめ  : 線幅が最後まで保たれる（または少し膨らむ）
    はね  : 端の直前で向きが急に変わり、短く跳ねる
    はらい: 端に向かって線幅がだんだん細くなる
    点    : 骨格が短く、両端とも端点の小さな画

今は検出と統計（書き手ごとの「はらいの細さ」「はねの角度」など）までで、
フォントへの反映は骨格＋線幅モデルを使う次の段階で行う（docs/ROADMAP.md）。
判定が微妙な端点の分類は、将来 AI（小さな分類器）で補う余地がある。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize

TOME, HANE, HARAI, TEN, START = "tome", "hane", "harai", "ten", "start"
KIND_LABELS = {TOME: "とめ", HANE: "はね", HARAI: "はらい", TEN: "点", START: "書き始め"}
# オーバーレイの色（BGR）
KIND_COLORS = {TOME: (200, 90, 20), HANE: (40, 40, 220), HARAI: (40, 170, 40), TEN: (160, 60, 160),
               START: (150, 150, 150)}

# 分類のしきい値（docs/ARCHITECTURE.md に根拠。実データで調整する）
HARAI_TAPER = 0.62      # 端の線幅 / 胴体の線幅 がこれ以下ならはらい
HANE_ANGLE_DEG = 45.0   # 端の直前の向きの変化がこれ以上ならはね
HANE_UP = 0.3           # はねの向きの上向き成分（これ以上なら上に跳ねている）
HANE_SHARP_DEG = 75.0   # 上向き成分が小さくても、これ以上鋭く折り返していればはね
HANE_MAX_LEN = 0.30     # はねの曲がり角を探す範囲（端からの距離, em 比）
TRACE_LEN = 0.45        # 端点から骨格をたどる長さ（em 比）

_NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Endpoint:
    x: float              # 端点の位置（em 比）
    y: float
    kind: str
    taper: float          # 端の線幅 / 胴体の線幅（1 未満で細くなる）
    hook_deg: float       # 端の直前の向きの変化（度）
    hook_len: float       # 向きが変わってから端までの長さ（em 比）
    body_width: float     # 胴体の線幅（em 比）
    hook_vector: tuple[float, float] | None = None  # 折れから終点まで（右・下が正）
    end_vector: tuple[float, float] | None = None  # 終点手前からの向き（右・下が正）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StrokeStats:
    counts: dict[str, int] = field(default_factory=dict)
    harai_taper: float | None = None     # はらいの先の細さ（中央値）
    hane_angle: float | None = None      # はねの角度（中央値）
    hane_len: float | None = None        # はねの長さ（中央値, em 比）
    tome_bulge: float | None = None      # とめの膨らみ（端の線幅 / 胴体, 中央値）

    def to_dict(self) -> dict:
        return asdict(self)


def _degree(skel: np.ndarray) -> np.ndarray:
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    return cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT) * skel


def _trace(skel: np.ndarray, start: tuple[int, int], max_steps: int,
           stop_at_junction: bool = True) -> list[tuple[int, int]]:
    """端点から骨格をたどった画素の列。

    stop_at_junction=True なら分岐点で止まる（ヒゲ取り用）。
    False なら分岐点を通り抜け、それまでの進行方向に最もまっすぐ続く枝を選ぶ
    （太い画の曲がり角の外側にできる短い枝で追跡が止まらないようにするため）。
    """
    h, w = skel.shape
    path = [start]
    seen = {start}
    cur = start
    deg = _degree(skel)
    for _ in range(max_steps):
        nxt = []
        for dy, dx in _NEIGHBORS:
            y, x = cur[0] + dy, cur[1] + dx
            if 0 <= y < h and 0 <= x < w and skel[y, x] and (y, x) not in seen:
                nxt.append((y, x))
        if not nxt:
            break
        if len(path) >= 4:
            d = np.array(cur, float) - np.array(path[-4], float)
            d /= np.linalg.norm(d) + 1e-9
            # 進行方向に近い候補を優先。僅差なら縦横の隣を優先する
            nxt.sort(key=lambda p: -(np.dot(d, np.array(p, float) - np.array(cur, float)))
                     + 0.01 * (abs(p[0] - cur[0]) + abs(p[1] - cur[1])))
        else:
            nxt.sort(key=lambda p: abs(p[0] - cur[0]) + abs(p[1] - cur[1]))
        cur = nxt[0]
        path.append(cur)
        # 選ばなかった隣接画素は「通過済み」にして、すぐ隣に戻ってこないようにする
        seen.update(nxt)
        if stop_at_junction and deg[cur] >= 3:
            break
    return path


def _prune(skel: np.ndarray, dt: np.ndarray, iterations: int = 2) -> np.ndarray:
    """骨格のヒゲ（線端の角から生える短い枝）を除く。

    角張った線端を細線化すると、角に向かって短い枝が出る。
    分岐点までの長さがその場所の線幅より短い枝はヒゲとみなして消す。
    """
    skel = skel.copy()
    for _ in range(iterations):
        deg = _degree(skel)
        ends = list(zip(*np.nonzero((deg == 1) & skel)))
        removed = False
        for e in ends:
            branch = _trace(skel, e, max_steps=int(dt.max() * 3) + 5)
            last = branch[-1]
            if _degree(skel)[last] >= 3 and len(branch) - 1 <= dt[last] * 2.0:
                for p in branch[:-1]:
                    skel[p] = False
                removed = True
        if not removed:
            break
    return skel


def _angle(v1: np.ndarray, v2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    c = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))
    return math.degrees(math.acos(c))


def _is_start(pts: np.ndarray, px: int) -> bool:
    """書き始めの端点か。日本語の画は上→下、左→右に書くので、
    端点から本体が下向き、または右向き（ほぼ水平）に伸びていれば書き始めとみなす。
    教科書体などは書き始めも細く入るので、これを除かないとはらいと区別できない。"""
    k = min(len(pts) - 1, max(4, int(0.15 * px)))
    v = pts[k] - pts[0]  # (dy, dx)
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        return False
    dy, dx = v / norm
    return dy > 0.35 or (dx > 0.8 and abs(dy) < 0.35)


def detect_endpoints(binary: np.ndarray) -> tuple[list[Endpoint], np.ndarray]:
    """端点を検出して分類する。戻り値: (端点のリスト, 枝払い後の骨格)。"""
    px = binary.shape[0]
    fg = binary > 0
    if fg.sum() < 10:
        return [], np.zeros_like(fg)
    dt = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
    skel = _prune(skeletonize(fg), dt)
    deg = _degree(skel)
    out: list[Endpoint] = []
    max_steps = int(TRACE_LEN * px)
    for e in zip(*np.nonzero((deg == 1) & skel)):
        path = _trace(skel, e, max_steps, stop_at_junction=False)
        n = len(path)
        pts = np.array(path, dtype=np.float64)  # (y, x)
        widths = np.array([dt[p] * 2 for p in path])
        if n < 4:
            continue
        reached_other_end = _degree(skel)[path[-1]] == 1 and n < max_steps
        body = float(np.median(widths[n // 2:])) if n >= 8 else float(widths.max())
        # 骨格の端は角張った線端では線幅の半分ほど内側で止まるので、先頭数点の平均を端の幅とする
        k_tip = max(2, n // 7)
        tip = float(np.mean(widths[:k_tip]))
        taper = tip / max(body, 1e-6)
        # はねの判定：端から骨格をたどり、曲がり角（向きの変化が最大の点）を探す。
        # はねは「画が下りてきて、角で上向きに跳ね返る」形なので、
        #   ・角から端へ向かう部分（はね）は上向き
        #   ・角から先の本体は上か横に伸びる（下には伸びない）
        # を条件にする。画の始点の「入り」は本体が下に伸びるので除外できる。
        # はねの長さは書き手や書体で大きく違う（教科書体だと 0.2em 以上）ので長さでは区別しない。
        span = max(4, int(0.1 * px))
        hook, k_best = 0.0, 0
        for k in range(3, n - span):
            if np.linalg.norm(pts[0] - pts[k]) / px > HANE_MAX_LEN:
                break
            a = _angle(pts[k] - pts[0], pts[k + span] - pts[k])
            if a > hook:
                hook, k_best = a, k
        is_hane = False
        if k_best:
            hook_vec = pts[0] - pts[k_best]               # 角 → 端（y は下向き）
            main_vec = pts[k_best + span] - pts[k_best]   # 角 → 本体
            up_ratio = -hook_vec[0] / max(np.linalg.norm(hook_vec), 1e-6)
            main_not_down = main_vec[0] <= 0.3 * np.linalg.norm(main_vec)
            # 上向きにはっきり跳ねる（教科書体の浅いはねで 0.4 程度）か、
            # ほぼ横向きでも鋭く折り返す（Noto の「小」のはね：上向き 0.17・曲がり 88°）ならはね
            up = up_ratio > HANE_UP or (up_ratio > 0.08 and hook >= HANE_SHARP_DEG)
            is_hane = hook >= HANE_ANGLE_DEG and up and main_not_down
        hook_len = float(np.linalg.norm(pts[0] - pts[k_best])) / px if k_best else 0.0
        stroke_len = n / px

        if reached_other_end and stroke_len < max(0.12, 2.5 * body / px):
            kind = TEN
        elif is_hane:
            kind = HANE
        elif _is_start(pts, px):
            kind = START
        elif taper <= HARAI_TAPER:
            kind = HARAI
        else:
            kind = TOME
        vector = tuple((hook_vec[::-1] / px).tolist()) if kind == HANE else None
        end_vector = None
        if kind in (TOME, HARAI):
            # 分岐を越えて別の画を参照しない。終端から約 0.08 em の弦を使う。
            for j in range(1, n):
                if deg[path[j]] >= 3:
                    break
                delta = (pts[0] - pts[j]) / px
                if np.linalg.norm(delta) >= .08:
                    end_vector = tuple(delta[::-1].tolist())
                    break
        out.append(Endpoint(e[1] / px, e[0] / px, kind, taper, hook, hook_len, body / px,
                            vector, end_vector))
    return out, skel


def summarize(endpoints: list[Endpoint]) -> StrokeStats:
    by: dict[str, list[Endpoint]] = {}
    for e in endpoints:
        by.setdefault(e.kind, []).append(e)

    def med(vals):
        return float(np.median(vals)) if vals else None

    return StrokeStats(
        counts={k: len(v) for k, v in by.items()},
        harai_taper=med([e.taper for e in by.get(HARAI, [])]),
        hane_angle=med([e.hook_deg for e in by.get(HANE, [])]),
        hane_len=med([e.hook_len for e in by.get(HANE, [])]),
        tome_bulge=med([e.taper for e in by.get(TOME, [])]),
    )


def overlay(binary: np.ndarray, scale: int = 2, show_corners: bool = True) -> np.ndarray:
    """字形に骨格・端点の分類・鋭い角を色分けして重ねた BGR 画像。"""
    from .features import measure

    eps, skel = detect_endpoints(binary)
    h, w = binary.shape
    img = np.full((h, w, 3), 255, np.uint8)
    img[binary > 0] = (185, 185, 185)
    if show_corners:
        m = measure(binary)
        if m is not None:
            r = max(2, int(round(0.35 * m.stroke_width * h)))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
            changed = (cv2.morphologyEx(binary, cv2.MORPH_OPEN, k) < binary).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] <= r * r:
                    img[labels == i] = (0, 200, 240)  # 鋭い角（黄）
    img[skel] = (120, 120, 120)
    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
    for e in eps:
        c = (int(e.x * w * scale), int(e.y * h * scale))
        cv2.circle(img, c, 5 * scale, KIND_COLORS[e.kind], -1, lineType=cv2.LINE_AA)
    return img


def overlay_sheet(glyphs: dict[str, np.ndarray], chars: str | None = None, cols: int = 8,
                  title: str = "") -> np.ndarray:
    """複数の字のオーバーレイを並べ、凡例と統計を付けた確認用シート（BGR）。"""
    from PIL import Image, ImageDraw, ImageFont

    from .fonts import system_label_font_path

    chars = [c for c in (chars or "".join(glyphs)) if c in glyphs]
    cell = 2 * next(iter(glyphs.values())).shape[0] if glyphs else 256
    rows = max(1, math.ceil(len(chars) / cols))
    head = 110
    sheet = Image.new("RGB", (cols * cell, head + rows * (cell + 30)), (255, 255, 255))
    fp = system_label_font_path()
    font = ImageFont.truetype(fp, 22) if fp else ImageFont.load_default()
    small = ImageFont.truetype(fp, 18) if fp else ImageFont.load_default()
    d = ImageDraw.Draw(sheet)

    all_eps: list[Endpoint] = []
    for i, ch in enumerate(chars):
        eps, _ = detect_endpoints(glyphs[ch])
        all_eps += eps
        ov = cv2.cvtColor(overlay(glyphs[ch]), cv2.COLOR_BGR2RGB)
        r, c = divmod(i, cols)
        x, y = c * cell, head + r * (cell + 30)
        sheet.paste(Image.fromarray(ov), (x, y + 28))
        d.text((x + 8, y + 2), ch, fill=(0, 0, 0), font=font)
        d.rectangle([x, y + 28, x + cell - 1, y + 28 + cell - 1], outline=(220, 220, 220))

    st = summarize(all_eps)
    d.text((10, 8), title or "とめ・はね・はらいの検出結果", fill=(0, 0, 0), font=font)
    x = 10
    for k in (TOME, HANE, HARAI, TEN, START):
        b, g, r = KIND_COLORS[k]
        d.ellipse([x, 46, x + 18, 64], fill=(r, g, b))
        label = f"{KIND_LABELS[k]} {st.counts.get(k, 0)}"
        d.text((x + 24, 42), label, fill=(0, 0, 0), font=small)
        x += 24 + int(d.textlength(label, font=small)) + 24
    d.rectangle([x, 46, x + 18, 64], fill=(240, 200, 0))
    d.text((x + 24, 42), "鋭い角", fill=(0, 0, 0), font=small)

    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    d.text((10, 76), f"はらいの先の細さ {f(st.harai_taper, '.2f')} / はねの角度 {f(st.hane_angle, '.0f')}° / "
           f"はねの長さ {f(st.hane_len, '.3f')}em / とめの膨らみ {f(st.tome_bulge, '.2f')}",
           fill=(60, 60, 60), font=small)
    return cv2.cvtColor(np.asarray(sheet), cv2.COLOR_RGB2BGR)
