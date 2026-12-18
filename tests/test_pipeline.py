"""合成スキャンを使った往復テスト。

既知の癖で「記入済みシート」を合成し、解析でその癖を復元できるか確かめる。
アルゴリズムを変更したら、まずこれが通ることを確認する。
"""

from __future__ import annotations

import numpy as np
import pytest
from fontTools.ttLib import TTFont

from kusefont import config
from kusefont.builder import build_font
from kusefont.features import measure
from kusefont.fonts import render_glyph
from kusefont.pipeline import Project
from kusefont.scan import scan_image
from kusefont.simulate import FakeHand, fake_scan
from kusefont.style import StyleEstimate, StyleParams, estimate_style
from kusefont.template import boxes_for_page, generate_template, paginate


def test_template_layout_fits_page(tmp_path):
    paths = generate_template(tmp_path)
    assert any(p.suffix == ".pdf" for p in paths)
    for pc in paginate(config.TEMPLATE_CHARS):
        for b in boxes_for_page(pc):
            assert b.x > 0 and b.y > 0


def test_scan_recovers_all_cells(jp_face):
    img = fake_scan(jp_face, FakeHand(page_rotate_deg=3.0, perspective=0.03), page_index=0)
    res = scan_image(img)
    expected = [c for c in paginate(config.TEMPLATE_CHARS)[0]]
    assert res.page_index == 0
    assert res.markers_found == 4
    assert set(res.glyphs) == set(expected)


def test_second_page_detected(jp_face):
    res = scan_image(fake_scan(jp_face, FakeHand(), page_index=1))
    assert res.page_index == 1
    assert len(res.glyphs) > 20


@pytest.mark.parametrize("slant,rise", [(0.0, 0.0), (10.0, 0.0), (-6.0, 4.0)])
def test_style_estimation_roundtrip(jp_face, slant, rise):
    hand = FakeHand(slant_deg=slant, rise_deg=rise, thicken_px=0, size_scale=1.0)
    glyphs = {}
    for i in range(len(paginate(config.TEMPLATE_CHARS))):
        glyphs.update(scan_image(fake_scan(jp_face, hand, i)).glyphs)
    est = estimate_style(glyphs, jp_face)
    g = est.global_params
    assert abs(g.slant_deg - slant) <= 1.5
    assert abs(g.rise_deg - rise) <= 1.5
    assert abs(g.width_scale - 1.0) <= 0.08


def test_thicker_handwriting_gives_positive_weight(jp_face):
    glyphs = scan_image(fake_scan(jp_face, FakeHand(slant_deg=0, rise_deg=0, thicken_px=3), 0)).glyphs
    assert estimate_style(glyphs, jp_face).global_params.weight_delta > 0.003


def test_build_applies_slant(jp_face, tmp_path):
    est = StyleEstimate(StyleParams(slant_deg=12.0))
    out = build_font(jp_face, est, tmp_path / "t.ttf", "TestHand", charset="latin+kana")
    font = TTFont(out)
    assert font["name"].getDebugName(1) == "TestHand"
    assert ord("あ") in font.getBestCmap()
    # 書き出したフォントを描画して、傾きが付いていることを確認
    from kusefont.fonts import FontFace
    m = measure(render_glyph(FontFace(str(out), 0, "TestHand", "", True), "H"))
    base = measure(render_glyph(jp_face, "H"))
    assert m.slant_deg - base.slant_deg == pytest.approx(12.0, abs=2.0)


def test_build_rejects_base_family_name(jp_face, tmp_path):
    with pytest.raises(ValueError):
        build_font(jp_face, StyleEstimate(StyleParams()), tmp_path / "x.ttf", jp_face.family + " Hand")


def test_project_save_load(jp_face, tmp_path):
    p = Project(tmp_path / "proj")
    p.glyphs = {"あ": np.zeros((config.GLYPH_PX,) * 2, np.uint8) + 255}
    p.base = jp_face
    p.estimate = StyleEstimate(StyleParams(slant_deg=3.0))
    p.save()
    q = Project.load(tmp_path / "proj")
    assert q.base == jp_face
    assert q.estimate.global_params.slant_deg == 3.0
    assert set(q.glyphs) == {"あ"}


def test_unicode_path_io(tmp_path):
    from kusefont.io_utils import imread, imwrite
    p = tmp_path / "日本語フォルダ" / "画像.png"
    imwrite(p, np.full((10, 10), 200, np.uint8))
    assert imread(p, 0).shape == (10, 10)


# --- 実際の手書きに近いばらつきを入れた条件での精度 --------------------------------
# 字ごとの傾き SD 4°・回転 SD 2°・大きさ SD 7%・線のうねり・筆圧変化 を加えても、
# 全体の癖が実用的な精度で復元できることを確認する。
# 許容誤差は 4 条件 × 3 シードの検証で測った最大誤差（傾き 1.6°, 右上がり 1.4°, 横幅/大きさ 2.3%）に余裕を持たせたもの。
@pytest.mark.parametrize("slant,rise,thick,seed", [(0, 0, 0, 0), (8, 3, 2, 1), (-6, 5, 1, 2)])
def test_realistic_handwriting_estimation(jp_face, slant, rise, thick, seed):
    hand = FakeHand.realistic(slant_deg=slant, rise_deg=rise, thicken_px=thick, size_scale=1.0, seed=seed)
    glyphs = {}
    for i in range(len(paginate(config.TEMPLATE_CHARS))):
        glyphs.update(scan_image(fake_scan(jp_face, hand, i)).glyphs)
    assert len(glyphs) == len(config.TEMPLATE_CHARS)
    g = estimate_style(glyphs, jp_face).global_params
    assert abs(g.slant_deg - slant) <= 2.5
    assert abs(g.rise_deg - rise) <= 2.0
    assert abs(g.width_scale - 1.0) <= 0.04
    assert abs(g.size_scale - 1.0) <= 0.04
    if thick:
        assert g.weight_delta > 0.002


def test_import_font_as_reference(jp_face, tmp_path):
    """フォントを手本にすると、同じフォントをベースにしたとき癖はほぼゼロになるはず。"""
    p = Project(tmp_path / "proj")
    n = p.import_font(jp_face)
    assert n == len(config.TEMPLATE_CHARS)
    p.base = jp_face
    g = p.analyze().global_params
    assert abs(g.slant_deg) < 0.5 and abs(g.rise_deg) < 0.5
    assert abs(g.weight_delta) < 0.002 and abs(g.width_scale - 1) < 0.01


def test_bench_runs(jp_face):
    from kusefont.evaluate import bench
    r = bench(jp_face, jp_face, chars="あいうABC")
    assert r.before_iou == pytest.approx(1.0)
    assert r.after_iou > 0.9


# --- 字種ごとの癖 -------------------------------------------------------------------
def test_script_classification():
    from kusefont import scripts as S
    assert S.script_of("あ") == S.HIRAGANA and S.script_of("ア") == S.KATAKANA
    assert S.script_of("東") == S.KANJI and S.script_of("g") == S.LATIN_LOWER
    assert S.script_of("Q") == S.LATIN_UPPER and S.script_of("7") == S.DIGIT
    assert S.template_script("ア") == S.HIRAGANA  # 記入シートに無いカタカナはひらがなの値を借りる


def test_per_script_size_detected(jp_face):
    """ひらがなだけ 85% の大きさで書いた手本から、字種ごとの大きさを推定できる。"""
    import cv2
    from kusefont import scripts as S
    px = config.GLYPH_PX
    glyphs = {}
    for ch in config.TEMPLATE_CHARS:
        g = render_glyph(jp_face, ch, px)
        if S.script_of(ch) == S.HIRAGANA:
            ys, xs = np.nonzero(g)
            c = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
            g = cv2.warpAffine(g, cv2.getRotationMatrix2D(c, 0, 0.85), (px, px))
            g = np.where(g > 127, 255, 0).astype(np.uint8)
        glyphs[ch] = g
    est = estimate_style(glyphs, jp_face)
    assert est.per_script[S.HIRAGANA].size_scale == pytest.approx(0.85, abs=0.03)
    assert est.per_script[S.KANJI].size_scale == pytest.approx(1.0, abs=0.03)
    # カタカナは記入シートに無いので、ひらがなの値が使われる
    assert est.params_for("ア").size_scale == est.per_script[S.HIRAGANA].size_scale
    # 保存・読み込みで字種別の値が失われない
    assert StyleEstimate.from_dict(est.to_dict()).per_script.keys() == est.per_script.keys()


# --- 手書き風フォントでのベンチマーク（samples/handwriting がある環境だけ） ----------------
def test_handwriting_bench_regression(jp_face):
    from pathlib import Path
    from kusefont.evaluate import bench
    from kusefont.fonts import list_faces
    files = sorted((Path(__file__).resolve().parents[1] / "samples" / "handwriting").glob("*.ttf"))
    if not files:
        pytest.skip("samples/handwriting に手書き風フォントがありません（scripts/get_fonts.ps1 で取得）")
    results = [bench(list_faces(f)[0], jp_face) for f in files]
    gains = [r.after_iou - r.before_iou for r in results]
    # v0.2.5 時点（Noto Sans JP ベース）で平均 +0.09。これを大きく下回ったら退行
    assert np.mean(gains) > 0.07
    # 英数字の余白（字間）も手本に近づいていること（v0.2.5 時点で平均 0.038 → 0.018）
    assert np.mean([r.after_sb_err for r in results]) < 0.7 * np.mean([r.before_sb_err for r in results])



# --- 字間 ---------------------------------------------------------------------------
def test_letter_spacing_widens_advances(jp_face, tmp_path):
    from kusefont.fonts import FontFace, glyph_metrics
    est = StyleEstimate(StyleParams())
    a = build_font(jp_face, est, tmp_path / "a.ttf", "SpaceA", charset="あAB ")
    b = build_font(jp_face, est, tmp_path / "b.ttf", "SpaceB", charset="あAB ", letter_spacing=0.1)
    fa, fb = (FontFace(str(x), 0, n, "", True) for x, n in [(a, "SpaceA"), (b, "SpaceB")])
    for ch in "あAB ":
        assert glyph_metrics(fb, ch)[0] - glyph_metrics(fa, ch)[0] == pytest.approx(0.1, abs=0.002)
    # 全角は送り幅以外（字面の幅）は変わらない
    assert glyph_metrics(fb, "あ")[1] == pytest.approx(glyph_metrics(fa, "あ")[1], abs=0.002)


def test_font_input_spacing_matches_itself(jp_face):
    """同じフォントを手本にしたら、字間（余白）の誤差はほぼゼロのまま。"""
    from kusefont.evaluate import bench
    r = bench(jp_face, jp_face, chars="ABCDEFGHabcdefgh0123")
    assert r.after_sb_err < 0.005



@pytest.mark.parametrize("delta", [0.007, -0.005])
def test_weight_offset_keeps_fill(jp_face, delta):
    """太さを変えても、交差する画（「き」の横画など）の塗りが抜けない。"""
    import pathops
    from kusefont.fonts import open_font
    from kusefont.transform import GlyphFrame, transform_path
    f = open_font(jp_face.path, jp_face.index)
    gs = f.getGlyphSet()
    for ch in "きせ東":
        src = pathops.Path()
        gs[f.getBestCmap()[ord(ch)]].draw(src.getPen(glyphSet=gs))
        out = transform_path(src, StyleParams(weight_delta=delta), GlyphFrame(1000, 1000, 380))
        n_src = len(list(src.contours))
        # 塗りが抜けると内側に余計な輪郭（穴）が増える
        assert len(list(out.contours)) <= n_src + (0 if delta > 0 else 2), ch
        assert (abs(out.area) > abs(src.area)) == (delta > 0), ch
