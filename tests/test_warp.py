"""字ごとの非剛体変形（warp.py）の往復テスト。

ベースの字の画像を既知の滑らかな変位で曲げて「手書き」とし、輪郭を寄せると手本に近づくか、
線の太さが保たれるかを確かめる。
"""
from __future__ import annotations

import cv2
import numpy as np
import pathops
import pytest

from kusefont import config
from kusefont.fonts import open_face, render_glyph
from kusefont.transform import GlyphFrame
from kusefont.warp import _closeness, _padded, _stroke_px, flow_field, rasterize, redraw, target_image, warp_path


def _bend(img: np.ndarray, amp: float) -> np.ndarray:
    """右側ほど下がり、上側ほど右へずれる滑らかな変位で画像を曲げる。"""
    px = img.shape[0]
    yy, xx = np.mgrid[0:px, 0:px].astype(np.float32)
    mx = xx - amp * px * np.cos(np.pi * yy / px)
    my = yy - amp * px * np.sin(np.pi * xx / px)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR)


def _glyph(face, ch):
    font = open_face(face)
    name = font.getBestCmap()[ord(ch)]
    path = pathops.Path()
    font.getGlyphSet()[name].draw(path.getPen())
    path.simplify(fix_winding=True, clockwise=True)
    os2 = font["OS/2"]
    frame = GlyphFrame(font["head"].unitsPerEm, font["hmtx"][name][0],
                       (os2.sTypoAscender + os2.sTypoDescender) / 2)
    return path, frame


@pytest.mark.parametrize("ch", ["口", "永", "あ"])
def test_warp_moves_toward_handwriting(jp_face, ch):
    path, frame = _glyph(jp_face, ch)
    user = _bend(render_glyph(jp_face, ch), 0.04)
    out = warp_path(path, frame, user, 1.0)
    assert out is not path, "変形が採用されなかった"
    px = user.shape[0]
    base = rasterize(path, frame, px)
    w = _stroke_px(base)
    target = target_image(_padded(user), redraw(base, w), w)
    before = _closeness(redraw(base, w), target)
    after = _closeness(redraw(rasterize(out, frame, px), w), target)
    assert after > before + 0.05
    # 線の太さ（面積）はほぼ変わらない
    assert 0.85 < abs(out.area) / abs(path.area) < 1.15


def test_warp_keeps_identical_glyph(jp_face):
    """手本がベースと同じ形なら、ほとんど動かさない（骨格の描き直しによる誤差の範囲）。"""
    path, frame = _glyph(jp_face, "永")
    px = config.GLYPH_PX
    base = rasterize(path, frame, px)
    w = _stroke_px(base)
    base_r = redraw(base, w)
    target = target_image(_padded(render_glyph(jp_face, "永")), base_r, w)
    shift = np.linalg.norm(flow_field(base_r, target)[base > 0], axis=1)
    assert shift.mean() < 0.012 * px and shift.max() < 0.03 * px


PROBE = "永東京国語人入大文父水手子心寸止正田回九刀木本日月口土王小力己"
KANA = "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめも"


def _rows(field):
    """格子の行ごとの縦の変位（外接矩形比）の平均。上から下へ。"""
    return np.asarray(field)[..., 1].mean(axis=1)


@pytest.mark.parametrize("realistic", [False, True])
def test_mean_field_roundtrip(jp_face, realistic):
    """字の中ほどを持ち上げる癖を、書いた字の平均変位場から取り出せる。"""
    from kusefont.simulate import FakeHand, _hand_glyph
    from kusefont.warp import mean_fields
    lift = 0.06
    hand = FakeHand.realistic() if realistic else FakeHand(page_rotate_deg=0, perspective=0)
    hand.layout_lift = lift
    glyphs = {c: _hand_glyph(jp_face, c, config.GLYPH_PX, hand) for c in PROBE + KANA}
    fields = mean_fields(glyphs, jp_face)
    for s in ("kanji", "hiragana"):
        rows = _rows(fields[s])
        mid, ends = rows[3:5].mean(), (rows[:2].mean() + rows[-2:].mean()) / 2
        # 中ほどが上（画像座標で負）へ動く。変位場のぼかしと格子への集約で弱まるので、4 分の 1 以上残れば良い
        assert mid - ends < -0.25 * lift, (s, rows.round(3))
    # 癖を入れない手では、平均変位場はほぼ 0
    plain = FakeHand.realistic() if realistic else FakeHand(page_rotate_deg=0, perspective=0)
    glyphs = {c: _hand_glyph(jp_face, c, config.GLYPH_PX, plain) for c in PROBE + KANA}
    rows = _rows(mean_fields(glyphs, jp_face)["kanji"])
    assert abs(rows[3:5].mean() - (rows[:2].mean() + rows[-2:].mean()) / 2) < 0.1 * lift


def test_mean_field_applies_to_unwritten(jp_face, tmp_path):
    """書いていない字にも平均変位場が当たり、中ほどが持ち上がる。"""
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace
    from kusefont.style import StyleEstimate, StyleParams
    rows = np.zeros((8, 8, 2))
    rows[..., 1] = -0.05 * np.sin(np.pi * (np.arange(8) + 0.5) / 8)[:, None]
    est = StyleEstimate(StyleParams(), shape_fields={"kanji": rows.tolist()})
    outs = {}
    for k, st in (("off", 0.0), ("on", 1.0)):
        out = build_font(jp_face, est, tmp_path / f"{k}.ttf", "TestHand", charset="三",
                         shape_strength=st)
        outs[k] = render_glyph(FontFace(str(out), 0, "TestHand", "", True), "三")
    # 「三」の真ん中の横画が上へ動く
    def mid_bar(img):
        ys = np.nonzero(img.sum(axis=1))[0]
        y0, y1 = ys.min(), ys.max()
        band = img[y0 + (y1 - y0) // 4: y1 - (y1 - y0) // 4].sum(axis=1)
        return y0 + (y1 - y0) // 4 + np.argmax(band) - y0, y1 - y0
    (m_off, h_off), (m_on, h_on) = mid_bar(outs["off"]), mid_bar(outs["on"])
    assert m_on / h_on < m_off / h_off - 0.02


def test_part_habit_transfers_to_unwritten(jp_face, tmp_path):
    """書いた字（胆）の偏を持ち上げる癖が、同じ偏を持つ書いていない字（肝）に移る。"""
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace
    from kusefont.parts import part_fields, split
    from kusefont.simulate import FakeHand, _hand_glyph
    from kusefont.style import StyleEstimate, StyleParams
    src, dst = "胆", "肝"
    if not split(render_glyph(jp_face, src)) or not split(render_glyph(jp_face, dst)):
        pytest.skip("このフォントでは偏と旁を分けられない")
    hand = FakeHand(page_rotate_deg=0, perspective=0, slant_deg=0, rise_deg=0, size_scale=1.0,
                    thicken_px=0)
    hand.part_lift = 0.06
    fields = part_fields({src: _hand_glyph(jp_face, src, config.GLYPH_PX, hand)}, jp_face)
    assert f"{src}|left" in fields
    est = StyleEstimate(StyleParams(), part_fields=fields)

    def left_top(strength):
        out = build_font(jp_face, est, tmp_path / f"p{strength}.ttf", "TestHand", charset=dst,
                         part_strength=strength)
        img = render_glyph(FontFace(str(out), 0, "TestHand", "", True), dst)
        cut = int(split(render_glyph(jp_face, dst))[0].split)
        ys = np.nonzero(img[:, :cut])[0]
        return ys.min() / config.GLYPH_PX, ys.max() / config.GLYPH_PX

    t0, b0 = left_top(0.0)
    t1, b1 = left_top(1.0)
    # 偏が上へ動く（上端・下端とも）。持ち上げた量 0.06×字の高さ の半分以上
    assert t1 < t0 - 0.015 and b1 < b0 - 0.015, (t0, b0, t1, b1)


@pytest.mark.parametrize("realistic", [False, True])
def test_box_taper_roundtrip(jp_face, realistic):
    """口を下すぼみ、日・田を長方形に書く癖を、種類ごとに取り出せる。"""
    from kusefont.boxes import BOX_CHARS, measure
    from kusefont.simulate import FakeHand, _hand_glyph
    hand = FakeHand.realistic() if realistic else FakeHand(page_rotate_deg=0, perspective=0)
    hand.box_taper_single, hand.box_taper_multi = -0.25, 0.0
    glyphs = {c: _hand_glyph(jp_face, c, config.GLYPH_PX, hand) for c in BOX_CHARS + "呼知"}
    t = measure(glyphs, jp_face)
    assert t["single"] == pytest.approx(-0.25, abs=0.08 if realistic else 0.05), t
    assert abs(t["multi"]) < (0.08 if realistic else 0.05), t


def test_box_taper_applies_to_boxes_only(jp_face, tmp_path):
    """中が空の四角（口・呼の口）だけが台形になり、中に画のある四角（日）は変わらない。"""
    from kusefont.boxes import _hole_masks, taper
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace
    from kusefont.style import StyleEstimate, StyleParams
    out = {}
    for k, tp in (("off", {}), ("on", {"single": -0.3, "multi": 0.0})):
        est = StyleEstimate(StyleParams(), box_tapers=tp)
        f = build_font(jp_face, est, tmp_path / f"{k}.ttf", "TestHand", charset="口日")
        face = FontFace(str(f), 0, "TestHand", "", True)
        # 中が空の四角は内側の白い部分の形で測る（boxes.measure と同じ）。日は外枠で測る
        out[k] = {"口": taper(_hole_masks(render_glyph(face, "口"))[0][2]), "日": taper(render_glyph(face, "日"))}
    assert out["on"]["口"] - out["off"]["口"] == pytest.approx(-0.3, abs=0.05), out
    assert abs(out["on"]["日"] - out["off"]["日"]) < 0.02, out


def test_field_moves_middle_of_long_edges(jp_face, tmp_path):
    """角にしか点のない長い辺（口の縦画）も、途中が変位場に従って曲がる（SubdividePen）。"""
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace
    from kusefont.style import StyleEstimate, StyleParams
    rows = np.zeros((8, 8, 2))
    rows[..., 0] = 0.05 * np.sin(np.pi * (np.arange(8) + 0.5) / 8)[:, None]  # 中ほどの行だけ右へ
    est = StyleEstimate(StyleParams(), shape_fields={"kanji": rows.tolist()})
    out = build_font(jp_face, est, tmp_path / "on.ttf", "TestHand", charset="口", shape_strength=1.0)
    img = render_glyph(FontFace(str(out), 0, "TestHand", "", True), "口")
    ys = np.nonzero(img.sum(axis=1))[0]
    y0, y1 = ys.min(), ys.max()
    def left(y):
        return np.nonzero(img[y] > 127)[0].min()
    top, mid = left(y0 + (y1 - y0) // 8), left((y0 + y1) // 2)
    # 縦画の中ほどが上端より右へ出る（分けないと両端しか動かず、まっすぐのまま）
    assert mid - top >= 0.02 * img.shape[0], (top, mid)


def test_warp_fields_shared_across_weights(jp_face, tmp_path):
    """前の太さの変位場（warp_fields）を渡すと、計算し直さず同じ字に同じ動かし方で変形する（太さ違いで形を揃える）。"""
    from kusefont import warp as W
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace
    from kusefont.style import StyleEstimate, StyleParams

    def centroid(path, ch, **kw):
        out = build_font(jp_face, est, tmp_path / f"{path}.ttf", "TestHand", charset="口あ", **kw)
        img = render_glyph(FontFace(str(out), 0, "TestHand", "", True), ch) > 127
        ys, xs = np.nonzero(img)
        return np.array([xs.mean(), ys.mean()])

    est = StyleEstimate(StyleParams())
    hand = {"口": _bend(render_glyph(jp_face, "口"), 0.04), "あ": render_glyph(jp_face, "あ")}
    centroid("r", "口", warp_glyphs=hand, warp_strength=1.0)
    fields = dict(W.FIELDS)
    assert "口" in fields
    shifts = []
    for w in (-0.004, 0.012):
        plain = centroid(f"p{w}", "口", weight=w)
        moved = centroid(f"w{w}", "口", weight=w, warp_glyphs=hand, warp_strength=1.0, warp_fields=fields)
        assert set(W.APPLIED) == set(fields)
        shifts.append(moved - plain)
    assert np.abs(shifts[0]).max() > 1.0  # 変形が効いている
    assert np.abs(shifts[0] - shifts[1]).max() < 0.5, shifts  # 太さが違っても同じだけ動く
    # 渡した集合に無い字は変形しない
    build_font(jp_face, est, tmp_path / "none.ttf", "TestHand", charset="口あ", weight=0.012,
               warp_glyphs=hand, warp_strength=1.0, warp_fields={})
    assert W.APPLIED == []
