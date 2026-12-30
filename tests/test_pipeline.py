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
    assert S.fallback_script(S.KATAKANA) == S.HIRAGANA  # カタカナの推定値が無ければひらがなを借りる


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
    # カタカナは自分の推定値が使われる（ひらがなだけ縮めたのでカタカナは 1.0 付近）
    assert est.params_for("ア").size_scale == pytest.approx(1.0, abs=0.03)
    # カタカナの推定値が無いプロジェクトでは、ひらがなの値を借りる
    est.per_script.pop(S.KATAKANA)
    assert est.params_for("ア").size_scale == est.per_script[S.HIRAGANA].size_scale
    # 保存・読み込みで字種別の値が失われない
    assert StyleEstimate.from_dict(est.to_dict()).per_script.keys() == est.per_script.keys()


# --- 全角字の大きさと送り幅（docs/NEXT_STEPS.md A-1） ---------------------------------
def _ink_height(face, ch):
    ys = np.nonzero(render_glyph(face, ch))[0]
    return ys.max() - ys.min() + 1


def test_fullwidth_size_normalized(jp_face, tmp_path):
    """記入枠に小さく書いても、全角の字面はベースの大きさに揃い、送り幅は 1em のまま。

    字種間の大きさの比（ひらがなを漢字の 85% に書く）は残る。
    """
    import cv2
    from kusefont import scripts as S
    from kusefont.fonts import FontFace, glyph_metrics
    px = config.GLYPH_PX
    glyphs = {}
    for ch in config.TEMPLATE_CHARS:
        g = render_glyph(jp_face, ch, px)
        k = 0.8 * (0.85 if S.script_of(ch) == S.HIRAGANA else 1.0)
        ys, xs = np.nonzero(g)
        c = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
        g = cv2.warpAffine(g, cv2.getRotationMatrix2D(c, 0, k), (px, px))
        glyphs[ch] = np.where(g > 127, 255, 0).astype(np.uint8)
    est = estimate_style(glyphs, jp_face, with_strokes=False)
    # 全角字はひらがな 46 字（0.68）・カタカナと漢字 58 字（0.8）なので中央値は 0.8
    assert est.size_reference == pytest.approx(0.8, abs=0.03)
    assert StyleEstimate.from_dict(est.to_dict()).size_reference == est.size_reference
    chars = "あいかきくけ東京国日本AHab"
    out = build_font(jp_face, est, tmp_path / "n.ttf", "NormHand", charset=chars)
    built = FontFace(str(out), 0, "NormHand", "", True)
    for ch in "東京国日本":
        assert _ink_height(built, ch) / _ink_height(jp_face, ch) == pytest.approx(1.0, abs=0.05)
        assert glyph_metrics(built, ch)[0] == pytest.approx(1.0, abs=0.002)
    assert glyph_metrics(built, "あ")[0] == pytest.approx(1.0, abs=0.002)
    hira = np.mean([_ink_height(built, c) / _ink_height(jp_face, c) for c in "あいかきくけ"])
    assert hira == pytest.approx(0.85, abs=0.05)
    # 英字も同じ倍率で戻る（字面と送り幅の比は保たれる）
    adv, ink = glyph_metrics(built, "H")
    adv0, ink0 = glyph_metrics(jp_face, "H")
    assert ink / ink0 == pytest.approx(1.0, abs=0.05) and adv / adv0 == pytest.approx(1.0, abs=0.05)
    # 癖の強さ 0 ならベースそのままの大きさ
    out0 = build_font(jp_face, est, tmp_path / "z.ttf", "ZeroHand", charset="東", strength=0.0)
    assert _ink_height(FontFace(str(out0), 0, "ZeroHand", "", True), "東") == pytest.approx(
        _ink_height(jp_face, "東"), abs=2)


def test_set_global_shifts_per_script_and_per_char(jp_face, tmp_path):
    """GUI で全体値を変えると、字種別・文字別の値があっても出力に効く（比や差は保たれる）。"""
    from dataclasses import replace as replace_params

    from kusefont import scripts as S
    from kusefont.fonts import FontFace
    g = StyleParams(size_scale=0.8, slant_deg=2.0)
    est = StyleEstimate(g, per_char={"あ": replace_params(g, size_scale=0.7, slant_deg=5.0)},
                        per_script={S.HIRAGANA: replace_params(g, size_scale=0.72),
                                    S.KANJI: replace_params(g, size_scale=0.88)})
    est.set_global(replace_params(g, size_scale=0.96, slant_deg=6.0))
    assert est.per_script[S.HIRAGANA].size_scale == pytest.approx(0.72 * 1.2)
    assert est.per_script[S.KANJI].size_scale == pytest.approx(0.88 * 1.2)
    assert est.per_script[S.HIRAGANA].slant_deg == pytest.approx(6.0)
    assert est.per_char["あ"].size_scale == pytest.approx(0.7 * 1.2)
    assert est.per_char["あ"].slant_deg == pytest.approx(9.0)
    assert est.global_params.size_scale == pytest.approx(0.96)
    # 実際に書き出したフォントでも字面が大きくなる
    a = build_font(jp_face, StyleEstimate(StyleParams(), per_script={S.KANJI: StyleParams(size_scale=0.8)}),
                   tmp_path / "a.ttf", "SetA", charset="東")
    e = StyleEstimate(StyleParams(), per_script={S.KANJI: StyleParams(size_scale=0.8)})
    e.set_global(StyleParams(size_scale=1.1))
    b = build_font(jp_face, e, tmp_path / "b.ttf", "SetB", charset="東")
    ha = _ink_height(FontFace(str(a), 0, "SetA", "", True), "東")
    hb = _ink_height(FontFace(str(b), 0, "SetB", "", True), "東")
    assert hb / ha == pytest.approx(1.1, abs=0.04)


def test_font_reference_keeps_absolute_size(jp_face):
    """手本がフォントなら em に対する大きさに意味があるので、大きさの補正はしない。"""
    from kusefont.fonts import glyph_metrics
    chars = "あいうえおかきくけこ東京国日本"
    glyphs = {c: render_glyph(jp_face, c) for c in chars}
    sb = {c: glyph_metrics(jp_face, c)[0] - glyph_metrics(jp_face, c)[1] for c in chars}
    assert estimate_style(glyphs, jp_face, sb, with_strokes=False).size_reference == 1.0


def test_fullwidth_size_roundtrip_from_scan(jp_face):
    """合成スキャン（記入枠に 85% の大きさで書く）から、全角の大きさの基準を復元できる。"""
    hand = FakeHand.realistic(slant_deg=0, rise_deg=0, thicken_px=0, size_scale=0.85, seed=3)
    glyphs = {}
    for i in range(len(paginate(config.TEMPLATE_CHARS))):
        glyphs.update(scan_image(fake_scan(jp_face, hand, i)).glyphs)
    est = estimate_style(glyphs, jp_face, with_strokes=False)
    assert est.size_reference == pytest.approx(0.85, abs=0.03)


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
    # 記入シート 166 字（v0.3）・Noto Sans JP ベースで平均 +0.077。これを大きく下回ったら退行
    assert np.mean(gains) > 0.06
    # 角の丸さも手本に近づいていること（v0.3 で平均 1.9 → 1.4）
    assert np.mean([r.after_corner_err for r in results]) < 0.85 * np.mean([r.before_corner_err for r in results])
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


# --- 角の丸み ---------------------------------------------------------------------------
def test_corner_radius_roundtrip(jp_face):
    """ベースの角をラスタ上で 4px 丸めた字から、丸め半径 4px を復元できる。"""
    from kusefont.features import estimate_corner_radius, round_corners_raster
    r = render_glyph(jp_face, "口")
    m = measure(r)
    u = round_corners_raster(r, 4)
    assert estimate_corner_radius(u, r, m.stroke_width, m.stroke_width) * r.shape[0] == pytest.approx(4, abs=1)
    assert estimate_corner_radius(r, r, m.stroke_width, m.stroke_width) == 0


def test_round_corners_reduce_sharpness(jp_face, tmp_path):
    from kusefont.features import corner_score
    from kusefont.fonts import FontFace
    a = build_font(jp_face, StyleEstimate(StyleParams(), base_stroke_width=0.08), tmp_path / "a.ttf", "RoundA", charset="口田コE")
    b = build_font(jp_face, StyleEstimate(StyleParams(round_out=0.02), base_stroke_width=0.08), tmp_path / "b.ttf", "RoundB", charset="口田コE")
    fa, fb = FontFace(str(a), 0, "RoundA", "", True), FontFace(str(b), 0, "RoundB", "", True)
    for ch in "口田コE":
        # 丸め半径は線の半幅の 45% が上限なので、測定半径（4px）までは丸まらない。明確に減っていれば良い
        # 減り方はベースで 0.5〜0.67 倍と幅がある。重なった輪郭に割れ目ができる不具合では 1 倍を超える
        assert corner_score(render_glyph(fb, ch), 4) <= corner_score(render_glyph(fa, ch), 4) * 0.7, ch


# --- とめ・はね・はらい -------------------------------------------------------------------
def _canvas():
    return np.zeros((config.GLYPH_PX,) * 2, np.uint8)


def _poly(img, pts, widths):
    """幅の変わる折れ線を描く（はらい・はねのテスト用の人工的な画）。"""
    import cv2
    for (p0, p1), (w0, w1) in zip(zip(pts[:-1], pts[1:]), zip(widths[:-1], widths[1:])):
        for t in np.linspace(0, 1, 60):
            x = p0[0] + (p1[0] - p0[0]) * t
            y = p0[1] + (p1[1] - p0[1]) * t
            cv2.circle(img, (int(x), int(y)), max(1, int((w0 + (w1 - w0) * t) / 2)), 255, -1)
    return img


def test_detect_harai():
    from kusefont.strokes import HARAI, detect_endpoints
    # 右上から左下へ、先に行くほど細くなる画（左はらい）
    img = _poly(_canvas(), [(130, 30), (90, 100), (40, 160)], [16, 14, 3])
    kinds = {(round(e.x * 192 / 20), round(e.y * 192 / 20)): e.kind for e in detect_endpoints(img)[0]}
    assert HARAI in kinds.values()


def test_detect_hane():
    from kusefont.strokes import HANE, detect_endpoints
    # 上から下りてきて、左上に跳ねる画（「小」の縦画のはね）
    img = _poly(_canvas(), [(110, 20), (110, 160), (80, 140)], [14, 14, 6])
    assert HANE in [e.kind for e in detect_endpoints(img)[0]]


def test_detect_blunt_horizontal():
    from kusefont.strokes import HANE, HARAI, START, TOME, detect_endpoints
    # 太さが一定の横画：左端は書き始め、右端はとめ
    img = _poly(_canvas(), [(30, 96), (160, 96)], [14, 14])
    kinds = sorted(e.kind for e in detect_endpoints(img)[0])
    assert kinds == sorted([START, TOME])
    assert HANE not in kinds and HARAI not in kinds


def test_stroke_stats_and_sheet(jp_face):
    from kusefont.strokes import overlay_sheet
    glyphs = {c: render_glyph(jp_face, c) for c in "永人小"}
    est = estimate_style(glyphs, jp_face)
    assert set(est.stroke_stats) == {"user", "base"}
    sheet = overlay_sheet(glyphs, "永人小", cols=3)
    assert sheet.ndim == 3 and sheet.shape[1] > 0



# --- ベースフォントの選定・可変フォント ------------------------------------------------------
def test_choose_base_prefers_matching_weight(jp_face):
    """Bold で書いた手本には、Regular より Bold のベースが選ばれる（同じファミリーの TTC があるとき）。"""
    from pathlib import Path
    from kusefont.fonts import list_faces
    from kusefont.matching import choose_base
    bold_path = Path(jp_face.path).with_name(Path(jp_face.path).name.replace("Regular", "Bold"))
    if not bold_path.exists() or bold_path == Path(jp_face.path):
        pytest.skip("同じファミリーの Bold がありません")
    bold = list_faces(bold_path)[jp_face.index]
    glyphs = {c: render_glyph(bold, c) for c in "あいうかきく東京国永ABCabc012"}
    ranked = choose_base(glyphs, [jp_face, bold])
    assert ranked[0].face == bold
    assert all(r.synth_score is not None for r in ranked)


def test_variable_font_instances(tmp_path):
    """可変フォントの名前付きインスタンスを別々の候補として扱い、そこからフォントを作れる。"""
    from pathlib import Path
    from kusefont.fonts import glyph_metrics, list_faces
    root = Path(__file__).resolve().parents[1]
    vfs = [Path("/usr/share/fonts/truetype/google-fonts/Lora-Variable.ttf"),
           root / "fonts" / "NotoSansJP" / "NotoSansJP[wght].ttf"]  # Windows では get_fonts.ps1 で取得
    vf = next((p for p in vfs if p.exists()), None)
    if vf is None:
        pytest.skip("テスト用の可変フォントがありません")
    faces = list_faces(vf)
    assert len(faces) >= 2 and all(f.variation for f in faces)
    widths = [measure(render_glyph(f, "H")).stroke_width for f in faces]
    assert widths == sorted(widths) and widths[-1] > widths[0]  # ウェイト順に太くなる
    out = build_font(faces[-1], StyleEstimate(StyleParams()), tmp_path / "v.ttf", "VarTest", charset="latin")
    built = list_faces(out)[0]
    assert measure(render_glyph(built, "H")).stroke_width == pytest.approx(widths[-1], abs=0.01)
    assert glyph_metrics(built, "H")[0] == pytest.approx(glyph_metrics(faces[-1], "H")[0], abs=0.002)


def test_phone_json_import(tmp_path):
    """スマホ記入ページの JSON（png の data URL）を、スキャンと同じ形式で読める。"""
    import base64
    import json

    import cv2
    import numpy as np

    from kusefont import config, scan
    from kusefont.pipeline import Project

    img = np.zeros((config.GLYPH_PX, config.GLYPH_PX), np.uint8)
    cv2.line(img, (40, 60), (150, 62), 255, 7)
    ok, buf = cv2.imencode(".png", img)
    url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()
    blank = cv2.imencode(".png", np.zeros_like(img))[1]
    doc = {"format": "kusefont-phone", "version": 1, "glyph_px": config.GLYPH_PX, "pen": 0.035,
           "chars": {"一": {"png": url, "strokes": []},
                     "二": {"png": "data:image/png;base64," + base64.b64encode(blank.tobytes()).decode()}}}
    p = tmp_path / "日本語フォルダ" / "手書き.json"
    p.parent.mkdir()
    p.write_text(json.dumps(doc), encoding="utf-8")
    g, w = scan.load_phone_json(p)
    assert list(g) == ["一"] and g["一"].shape == (config.GLYPH_PX,) * 2 and not w
    proj = Project(tmp_path / "proj")
    assert proj.import_scans([p]) == 1 and "一" in proj.glyphs
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert Project(tmp_path / "p2").import_scans([bad]) == 0


def test_phone_page_charset_in_sync():
    """web/phone.html の文字セットが config.TEMPLATE_CHARS と一致している（ずれたら make_phone_page.py を実行）。"""
    from pathlib import Path

    from kusefont import config

    html = (Path(__file__).resolve().parent.parent / "web" / "phone.html").read_text(encoding="utf-8")
    assert f'Array.from("{config.TEMPLATE_CHARS}")' in html


def test_offset_survives_skia_glitch():
    """Skia が例外を出さずに輪郭の大半を消すことがある（Klee One の「差」を 3.39 単位細らせたとき）。
    面積の変化で検出し、幅を少し変えてやり直す。"""
    from pathlib import Path
    import pathops
    from kusefont import transform as T
    from kusefont.fonts import list_faces, open_face

    path = Path(__file__).resolve().parents[1] / "fonts" / "KleeOne" / "KleeOne-Regular.ttf"
    if not path.exists():
        pytest.skip("fonts/KleeOne がありません（scripts/get_fonts.ps1 で取得）")
    font = open_face(list_faces(path)[0])
    gs = font.getGlyphSet()
    p = pathops.Path()
    gs[font.getBestCmap()[ord("差")]].draw(p.getPen(glyphSet=gs))
    p.simplify(fix_winding=True)
    p = T._offset(p, -2.7)
    thin = T._offset(p, -3.39)
    assert abs(thin.area) > 0.75 * abs(p.area)


def test_weight_set(jp_face, tmp_path):
    """weight を渡すと太さだけが変わり、名前と usWeightClass が太さ違いのセットになる。"""
    from kusefont.fonts import FontFace
    est = StyleEstimate(StyleParams())
    ink = {}
    for style, cls, w in [("Light", 300, -0.006), ("Bold", 700, 0.012)]:
        out = build_font(jp_face, est, tmp_path / f"t-{style}.ttf", "TestHand", charset="あ永",
                         weight=w, style_name=style, weight_class=cls)
        f = TTFont(out)
        assert f["OS/2"].usWeightClass == cls
        assert f["name"].getDebugName(1) == f"TestHand {style}"
        assert f["name"].getDebugName(16) == "TestHand"
        assert f["name"].getDebugName(17) == style
        ink[style] = int((render_glyph(FontFace(str(out), 0, "TestHand", style, True), "永") > 0).sum())
    assert ink["Bold"] > ink["Light"] * 1.3


def test_bold_keeps_gaps_in_dense_kanji(jp_face, tmp_path):
    """太らせても、画の込み入った字（轟）は画の間のすき間が埋まらず、口のような字は十分太る。"""
    import cv2
    import numpy as np
    from kusefont.builder import build_font
    from kusefont.fonts import FontFace, render_glyph
    from kusefont.style import StyleEstimate, StyleParams

    def holes(img):
        cnts, hier = cv2.findContours((img > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        return 0 if hier is None else sum(1 for c, h in zip(cnts, hier[0]) if h[3] >= 0 and cv2.contourArea(c) >= 4)

    est = StyleEstimate(StyleParams())
    out = build_font(jp_face, est, tmp_path / "bold.ttf", "TestHand", charset="轟口", weight=0.03)
    face = FontFace(str(out), 0, "TestHand", "", True)
    base, bold = render_glyph(jp_face, "轟"), render_glyph(face, "轟")
    assert holes(bold) >= holes(base) - 1, (holes(base), holes(bold))
    ink = (render_glyph(face, "口") > 127).sum() / (render_glyph(jp_face, "口") > 127).sum()
    assert ink > 1.3, ink


def test_offset_does_not_fill_counters_klee(tmp_path):
    """Klee One で太らせて角を丸めても、帳・塙・蘭の画の間や穴が塗りつぶされない（Skia の取り違えを弾く）。"""
    import cv2
    from pathlib import Path
    from kusefont.fonts import FontFace, list_faces
    klee = Path(__file__).resolve().parents[1] / "fonts" / "KleeOne" / "KleeOne-Regular.ttf"
    if not klee.exists():
        pytest.skip("fonts/KleeOne が無い")
    base = list_faces(klee)[0]
    est = StyleEstimate(StyleParams(round_out=0.0052, round_in=0.0052))
    est.base_stroke_width = 0.052
    out = build_font(base, est, tmp_path / "m.ttf", "TestHand", charset="帳塙蘭", weight=0.009)
    face = FontFace(str(out), 0, "TestHand", "", True)
    for ch in "帳塙蘭":
        img = render_glyph(face, ch, 128) > 127
        thick = cv2.distanceTransform(img.astype(np.uint8), cv2.DIST_L2, 5).max()
        assert thick < 7.0, (ch, thick)  # 正常なら 6 前後。塗りつぶされると 13〜19
