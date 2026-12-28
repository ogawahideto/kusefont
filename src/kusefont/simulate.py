"""テスト・デモ用に「手書きっぽく記入したスキャン画像」を合成する。

既知の癖（傾き・右上がり・太さ・大きさ）を与えて記入シートを作るので、
解析結果がその値を復元できるかで、パイプライン全体の正しさを確かめられる。
紙に書かなくても開発を進められるようにするための仕組み。

FakeHand の項目は 2 種類ある:
- 癖（全体に一貫してかかる）: slant_deg, rise_deg, thicken_px, size_scale, width_scale
  → 解析で復元されるべき値
- ばらつき（字ごと・場所ごとにランダム）: char_*, elastic_*, pressure_*, ink_*
  → 解析が影響を受けてはいけないノイズ。実際の手書きの不安定さを模している
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, replace

import cv2
import numpy as np

from . import config as C
from .fonts import FontFace, has_glyph, render_glyph
from .template import boxes_for_page, paginate, render_page


@dataclass
class FakeHand:
    # --- 癖（解析で復元されるべき値） ---
    slant_deg: float = 8.0
    rise_deg: float = 3.0
    thicken_px: int = 2      # 記入枠ピクセル単位の膨張量
    size_scale: float = 0.92
    width_scale: float = 1.0
    # --- 字ごとのばらつき（標準偏差） ---
    char_slant_sd: float = 0.0     # 度
    char_rise_sd: float = 0.0      # 度
    char_rotate_sd: float = 0.0    # 度（字全体の回転）
    char_size_sd: float = 0.0      # 対数スケール（0.06 ≒ ±6%）
    char_offset_sd: float = 0.0    # 記入枠に対する比率
    # --- 線のうねり（elastic distortion） ---
    elastic_amp: float = 0.0       # 変位の大きさ（記入枠に対する比率）
    elastic_scale: float = 0.08    # うねりの細かさ（小さいほど細かく揺れる）
    # --- 筆圧による線幅の変化 ---
    pressure_px: float = 0.0       # 線幅の増減の振幅（記入枠ピクセル）
    # --- インクのムラ・かすれ ---
    ink_level: int = 35
    ink_var: float = 0.0           # インク濃度のばらつき
    # --- 撮影条件 ---
    page_rotate_deg: float = 2.0
    perspective: float = 0.02
    noise: float = 6.0
    seed: int = 0
    # スマホの終筆測定用（紙の合成には使わない）
    end_speed_ratio: float = 1.0
    hook_angle_deg: float = 0.0
    hook_length: float = 0.1
    # 離れた画（ン・シなど）を画ごとに重心を中心に回す角度（画像座標で時計回りが正）
    stroke_turn_deg: float = 0.0
    phone_slant_deg: float = 0.0  # 画の向き。0 で真下、正で左下（左払い）に傾ける
    # 横・左払い・縦・右払いの順。向き別の合成直線の往復テスト用。
    direction_angles: tuple[float, ...] = (0., 0., 0., 0.)
    direction_widths: tuple[float, ...] = (.05, .05, .05, .05)
    # 字の中の配置の癖：字の中ほどを字の高さに対してこの割合だけ上へ寄せる（上が詰まり下が伸びる）。
    # 傾き・大きさでは表せない非線形な癖。warp.mean_fields の往復テスト用
    layout_lift: float = 0.0
    # 部品の位置の癖：偏（左の部品）を字の高さに対してこの割合だけ上へずらす。parts の往復テスト用
    part_lift: float = 0.0
    # 四角を台形に書く癖（boxes.py）。中が空の四角（口）と中に画のある四角（日・田）で別に持つ。
    # 負なら下すぼみ。四角の字（boxes.BOX_CHARS）にだけかける
    box_taper_single: float = 0.0
    box_taper_multi: float = 0.0

    def direction_sample(self, group: int, px: int = 384) -> np.ndarray:
        """既知の角度と太さの直線。realistic では字ごとの回転と線のうねりを加える。"""
        rng = _char_rng(self, str(group))
        angle = math.radians(group*45 + self.direction_angles[group] + rng.normal(0, self.char_rotate_sd))
        vector = np.array([math.cos(angle), -math.sin(angle)]) * px * .36
        image = np.zeros((px, px), np.uint8)
        cv2.line(image, tuple(np.rint(px/2 - vector).astype(int)), tuple(np.rint(px/2 + vector).astype(int)),
                 255, max(1, round(self.direction_widths[group]*px)))
        if self.elastic_amp:
            image = _elastic(image, rng, self.elastic_amp * px, self.elastic_scale * px)
        return np.where(image >= 128, 255, 0).astype(np.uint8)

    def phone_stroke(self) -> list[list[float]]:
        """下向きの直線に既知の折り返しを付け、最後の 20% だけ速度を変える。

        phone_slant_deg で画全体を書き始めの点を中心に回し、左払いの向きにできる。
        """
        length = 0.4 + self.hook_length
        s = np.linspace(0, length, 101)
        angle = np.deg2rad(self.hook_angle_deg)
        tail = np.maximum(s - 0.4, 0)
        t = np.minimum(s, 0.8 * length) + np.maximum(s - 0.8 * length, 0) / self.end_speed_ratio
        dx, dy = tail * np.sin(angle), np.minimum(s, 0.4) + tail * np.cos(angle)
        slant = np.deg2rad(self.phone_slant_deg)
        c, si = np.cos(slant), np.sin(slant)
        return np.column_stack((0.5 + dx * c - dy * si, 0.2 + dx * si + dy * c,
                                np.round(t * 500))).tolist()

    @staticmethod
    def realistic(**overrides) -> "FakeHand":
        """実際の手書きに近いばらつきを入れたプリセット。"""
        base = FakeHand(
            char_slant_sd=4.0, char_rise_sd=2.0, char_rotate_sd=2.0,
            char_size_sd=0.07, char_offset_sd=0.035,
            elastic_amp=0.025, elastic_scale=0.08,
            pressure_px=2.0, ink_var=25.0,
            page_rotate_deg=3.0, perspective=0.025, noise=8.0,
        )
        return replace(base, **overrides)


def _smooth_field(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """平均 0・最大振幅 ≒ 1 の滑らかなランダム場。"""
    f = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigma)
    m = np.abs(f).max()
    return f / m if m > 0 else f


def _elastic(g: np.ndarray, rng: np.random.Generator, amp_px: float, sigma: float) -> np.ndarray:
    h, w = g.shape
    dx = _smooth_field(rng, (h, w), sigma) * amp_px
    dy = _smooth_field(rng, (h, w), sigma) * amp_px
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(g, xs + dx, ys + dy, cv2.INTER_LINEAR, borderValue=0)


def _variable_width(g: np.ndarray, rng: np.random.Generator, base_px: float, amp_px: float,
                    sigma: float) -> np.ndarray:
    """場所によって太らせたり細らせたりする（筆圧の強弱）。"""
    binary = (g > 127).astype(np.uint8)
    r = base_px + _smooth_field(rng, g.shape, sigma) * amp_px  # 正 = 太らせる、負 = 細らせる
    d_out = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)  # 線の外側から線までの距離
    d_in = cv2.distanceTransform(binary, cv2.DIST_L2, 5)       # 線の内側から縁までの距離
    keep_in = (binary == 1) & (d_in > np.maximum(-r, 0))
    grow = (binary == 0) & (d_out <= np.maximum(r, 0))
    return ((keep_in | grow) * 255).astype(np.uint8)


def _char_rng(hand: FakeHand, ch: str) -> np.random.Generator:
    return np.random.default_rng([hand.seed, zlib.crc32(ch.encode("utf-8"))])


def _turn_parts(g: np.ndarray, deg: float) -> np.ndarray:
    """離れた塊ごとに、その重心を中心に deg 度（画像座標で時計回り）回す。"""
    n, labels = cv2.connectedComponents((g > 127).astype(np.uint8), connectivity=8)
    out = np.zeros_like(g)
    for i in range(1, n):
        part = np.where(labels == i, g, 0).astype(np.uint8)
        m = cv2.moments(part, binaryImage=True)
        if not m["m00"]:
            continue
        M = cv2.getRotationMatrix2D((m["m10"] / m["m00"], m["m01"] / m["m00"]), -deg, 1.0)
        out = np.maximum(out, cv2.warpAffine(part, M, g.shape[::-1], flags=cv2.INTER_LINEAR))
    return out


def _lift_layout(g: np.ndarray, lift: float) -> np.ndarray:
    """字の外接矩形の中で、高さ方向に sin 形の変位をかける（中ほどが lift×高さ だけ上がる）。"""
    ys, xs = np.nonzero(g)
    if len(ys) == 0:
        return g
    y0, y1 = ys.min(), ys.max() + 1
    h = max(y1 - y0, 1)
    px = g.shape[0]
    yy, xx = np.mgrid[0:px, 0:px].astype(np.float32)
    t = np.clip((yy - y0) / h, 0, 1)
    my = yy + lift * h * np.sin(np.pi * t)  # 出力の y に、元画像の少し下を持ってくる = 内容が上へ動く
    return cv2.remap(g, xx, my.astype(np.float32), cv2.INTER_LINEAR)


def _box_chars() -> str:
    from .boxes import BOX_CHARS
    return BOX_CHARS


def _taper(g: np.ndarray, t: float, hole: bool = False) -> np.ndarray:
    """外接矩形の中心を基準に、下ほど横幅を広げる台形の変形（t が負なら下すぼみ）。
    hole=True なら内側の白い部分の高さを基準にし、その部分の台形度がちょうど t になるようにする
    （boxes は中が空の四角をこの白い部分の形で測る）。"""
    if not t:
        return g
    ys, xs = np.nonzero(g)
    if len(ys) == 0:
        return g
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    h = max(ys.max() - ys.min(), 1)
    if hole:
        from .boxes import _holes
        hs = _holes(g, g.shape[0])
        if hs:
            x0, y0, x1, y1 = max(hs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            cy, h = (y0 + y1) / 2, max(y1 - y0, 1)
    px = g.shape[0]
    yy, xx = np.mgrid[0:px, 0:px].astype(np.float32)
    scale = 1 + t * (yy - cy) / h
    mx = cx + (xx - cx) / np.maximum(scale, 0.2)  # 出力の x に対応する元の x
    return cv2.remap(g, mx.astype(np.float32), yy, cv2.INTER_LINEAR)


def _taper_boxes(g: np.ndarray, ch: str, single: float, multi: float) -> np.ndarray:
    """四角の字はまるごと、それ以外の漢字は偏・旁などに分けて、中が空の四角（口）の部品だけを台形にする。"""
    from .boxes import _single_box
    from .parts import split
    from .scripts import script_of
    if ch in _box_chars():
        return _taper(g, single, hole=True) if _single_box(g) else _taper(g, multi)
    if not single or script_of(ch) != "kanji":
        return g
    out = g.copy()
    for q in split(g):
        x0, y0, x1, y1 = q.box
        crop = np.zeros_like(g)
        crop[y0:y1, x0:x1] = g[y0:y1, x0:x1]
        if _single_box(crop):
            out[y0:y1, x0:x1] = _taper(crop, single, hole=True)[y0:y1, x0:x1]
    return out


def _lift_left_part(g: np.ndarray, lift: float) -> np.ndarray:
    """左右に分かれる字（parts.split）の左の部品だけを上へずらす。"""
    from .parts import split
    ps = split(g)
    if not ps or ps[0].side != "left":
        return g
    cut = int(ps[0].split)
    ys = np.nonzero(g)[0]
    dy = int(round(lift * (ys.max() - ys.min())))
    out = g.copy()
    out[:, :cut] = 0
    out[:max(0, g.shape[0] - dy), :cut] = g[dy:, :cut]
    return out


def _hand_glyph(face: FontFace, ch: str, px: int, h: FakeHand) -> np.ndarray:
    rng = _char_rng(h, ch)
    g = render_glyph(face, ch, px).astype(np.uint8)
    if h.stroke_turn_deg:
        g = _turn_parts(g, h.stroke_turn_deg)
    if h.layout_lift:
        g = _lift_layout(g, h.layout_lift)
    if h.part_lift:
        g = _lift_left_part(g, h.part_lift)
    if h.box_taper_single or h.box_taper_multi:
        g = _taper_boxes(g, ch, h.box_taper_single, h.box_taper_multi)
    cx, cy = px / 2, px * (C.BASELINE_RATIO - 0.38)  # em の中心付近

    slant = h.slant_deg + rng.normal(0, h.char_slant_sd)
    rise = h.rise_deg + rng.normal(0, h.char_rise_sd)
    rot = math.radians(rng.normal(0, h.char_rotate_sd))
    s = h.size_scale * math.exp(rng.normal(0, h.char_size_sd))
    sw = s * h.width_scale
    off = rng.normal(0, h.char_offset_sd, 2) * px

    ts, tr = math.tan(math.radians(slant)), math.tan(math.radians(rise))
    R = np.array([[math.cos(rot), math.sin(rot)], [-math.sin(rot), math.cos(rot)]])
    # 画像座標（y 下向き）: x' = x - y*tan(slant), y' = y - x*tan(rise)
    A = R @ np.array([[1, -ts], [-tr, 1]]) @ np.diag([sw, s])
    b = np.array([cx, cy]) + off - A @ np.array([cx, cy])
    M = np.hstack([A, b[:, None]]).astype(np.float32)
    g = cv2.warpAffine(g, M, (px, px), flags=cv2.INTER_LINEAR)

    if h.elastic_amp > 0:
        g = _elastic(g, rng, h.elastic_amp * px, h.elastic_scale * px)
    if h.pressure_px > 0:
        g = _variable_width(g, rng, h.thicken_px, h.pressure_px, px * 0.12)
    elif h.thicken_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * h.thicken_px + 1,) * 2)
        g = cv2.dilate(g, k)
    return g


def _ink(hand: FakeHand, ch: str, shape: tuple[int, int], px: int) -> np.ndarray:
    """インクの濃さ（場所によるムラ）。"""
    if hand.ink_var <= 0:
        return np.full(shape, hand.ink_level, np.float32)
    rng = _char_rng(hand, ch + "#ink")
    field = _smooth_field(rng, shape, px * 0.1)
    return np.clip(hand.ink_level + field * hand.ink_var + hand.ink_var * 0.5, 0, 200)


def fake_scan(face: FontFace, hand: FakeHand = FakeHand(), page_index: int = 0,
              chars: str = C.TEMPLATE_CHARS) -> np.ndarray:
    """記入済みシートを撮影した風の BGR 画像を返す。"""
    rng = np.random.default_rng(hand.seed)
    page_chars = paginate(chars)[page_index]
    page = np.asarray(render_page(page_chars, page_index)).copy()
    for b in boxes_for_page(page_chars):
        if not has_glyph(face, b.char):
            continue
        g = _hand_glyph(face, b.char, b.size, hand)
        region = page[b.y:b.y + b.size, b.x:b.x + b.size]
        mask = g > 127
        ink = _ink(hand, b.char, g.shape, b.size)
        region[mask] = np.minimum(region[mask], ink[mask]).astype(np.uint8)

    h, w = page.shape
    # 撮影時の傾きと台形歪み
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = hand.perspective * w
    dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
    P = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), hand.page_rotate_deg, 1.0)
    R3 = np.vstack([R, [0, 0, 1]])
    out = cv2.warpPerspective(page, R3 @ P, (w, h), borderValue=230)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out = np.clip(out.astype(np.float32) + rng.normal(0, hand.noise, out.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
