"""標準の書き方（standard.py）と、離れた画の向きの往復テスト。"""
import numpy as np
import pytest

from kusefont import standard
from kusefont.builder import build_font
from kusefont.fonts import list_faces, render_glyph
from kusefont.simulate import FakeHand, _hand_glyph
from kusefont.style import estimate_style


def test_table():
    assert [s.kind + s.ending for s in standard.strokes("ン")] == ["Dt", "Tr"]
    assert [s.kind for s in standard.strokes("ソ")] == ["D", "P"]
    # 濁点・半濁点・小書きの字
    assert [s.kind for s in standard.strokes("が")] == ["C", "P", "D", "D", "D"]
    assert len(standard.strokes("ぱ")) == 4
    assert standard.strokes("ッ") == standard.strokes("ツ")
    assert standard.strokes("漢") is None
    for ch in "あいうアイウ0123456789ンソシツ":
        assert standard.strokes(ch), ch


def test_confusable_ranges_are_disjoint():
    """ン・シの点と払い上げ、ソ・ツの点と左払いは、向きの範囲が重ならない（取り違えない）。"""
    n, so = standard.strokes("ン"), standard.strokes("ソ")
    assert n[0].hi < so[0].lo
    # 払い上げ（↗）と左払い（↙）は向きを問わない線としても重ならない
    assert n[1].hi + 180 < so[1].lo or n[1].lo + 180 > so[1].hi


def test_measurable():
    assert standard.slant_measurable("ン") is False
    assert standard.rise_measurable("ン") is False
    assert standard.slant_measurable("け") is True
    assert standard.rise_measurable("ハ") is False
    assert standard.slant_measurable("1") is True
    assert standard.slant_measurable("東") is None


def _parts(face, ch):
    parts = standard.image_parts(render_glyph(face, ch, 256))
    return sorted((p.cy, p.angle) for p in parts)


def _glyphs(face, hand, chars):
    return {c: _hand_glyph(face, c, 256, hand) for c in chars}


@pytest.mark.parametrize("realistic", [False, True])
def test_stroke_turn_roundtrip(jp_face, tmp_path, realistic):
    """離れた画を -10 度回して書いた手本から、生成フォントの画の向きが同じだけ変わる。"""
    kw = dict(slant_deg=0, rise_deg=0, thicken_px=0, stroke_turn_deg=-10.0, seed=2)
    hand = FakeHand.realistic(**kw, char_rotate_sd=0) if realistic else FakeHand(**kw)
    chars = "ンシけこにあいう"
    glyphs = _glyphs(jp_face, hand, chars)
    est = estimate_style(glyphs, jp_face, with_strokes=False)
    assert "ン" in est.stroke_parts and "シ" in est.stroke_parts
    out = list_faces(build_font(jp_face, est, tmp_path / "t.ttf", "KuseTurn", "ンシ"))[0]
    for ch in "ンシ":
        before, after = _parts(jp_face, ch), _parts(out, ch)
        written = sorted((p.cy, p.angle) for p in standard.image_parts(glyphs[ch]))
        assert len(before) == len(after) == len(written)
        for (_, a0), (_, a1), (_, aw) in zip(before, after, written):
            if not realistic:
                assert (a1 - a0 + 90) % 180 - 90 == pytest.approx(-10, abs=3.5), ch
            # 字ごとのばらつきやうねりがあっても、実際に書いた画の向きに揃う
            assert (a1 - aw + 90) % 180 - 90 == pytest.approx(0, abs=4), ch


def test_slant_not_measured_without_verticals(jp_face):
    """縦画のない字（ン・ソ）の傾きは測らず、全体の値を使う。投影の鋭さが最大になる角に張り付かない。"""
    hand = FakeHand(slant_deg=12, rise_deg=0, thicken_px=0, seed=1)
    est = estimate_style(_glyphs(jp_face, hand, "ンソけはにイ十"), jp_face, with_strokes=False)
    assert est.deltas["ン"]["slant_deg"] is None
    assert est.per_char["ン"].slant_deg == pytest.approx(est.global_params.slant_deg)
    assert est.global_params.slant_deg == pytest.approx(12, abs=2)


def test_rising_stroke_stays_rising(jp_face):
    """手本の払い上げが立っていても、ンの 2 画目はソの払いの向きまでは回さない。"""
    from kusefont.fonts import open_face
    import pathops

    font = open_face(jp_face)
    gs = font.getGlyphSet()
    name = font.getBestCmap()[ord("ン")]
    path = pathops.Path()
    gs[name].draw(path.getPen(glyphSet=gs))
    target = [[0.2, 0.15, 30.0], [0.55, 0.68, -85.0]]
    out = standard.align_parts(path, "ン", target, 1.0)
    angles = sorted(standard._orient(p.angle, *standard.KIND_ANGLE["T"][1:]) or p.angle
                    for _, p in standard._path_parts(out))
    lo, hi = standard.strokes("ン")[1].lo, standard.strokes("ン")[1].hi
    assert lo - 1 <= angles[0] <= hi
