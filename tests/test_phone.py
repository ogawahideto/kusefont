import numpy as np
import pytest

from kusefont.io_utils import write_json
from kusefont.phone import analyze_phone, measure_end
from kusefont.simulate import FakeHand


def test_phone_roundtrip(tmp_path):
    path = tmp_path / "筆跡.json"
    strokes = [FakeHand.realistic(end_speed_ratio=r).phone_stroke() for r in (0.4, 1, 0.75)]
    strokes.append(FakeHand.realistic(hook_angle_deg=135).phone_stroke())
    write_json(path, {"format": "kusefont-phone", "chars": {"字": {"strokes": strokes}}})
    rows = analyze_phone(path)["strokes"]
    assert [r["kind"] for r in rows] == ["tome", "harai", "unknown", "hane"]
    assert rows[0]["speed_ratio"] == pytest.approx(0.4, abs=0.01)
    assert rows[-1]["hook_deg"] == pytest.approx(135)
    assert rows[-1]["hook_len"] == pytest.approx(0.1)


@pytest.mark.parametrize("points", [[], None, [[0, 0, 0]], [[x / 10, 0, 0] for x in range(7)],
                                    [[0, 0, 1]] * 6, [[0, 1]] * 5])
def test_insufficient_points(points):
    assert measure_end(points)["kind"] == "unknown"


def test_coalesced_events():
    points = FakeHand(end_speed_ratio=0.4).phone_stroke()
    for point in points:
        point[2] = 10 * (point[2] // 10)
    assert measure_end(points)["kind"] == "tome"
    assert measure_end(points[:10] + points[-1:])["kind"] == "unknown"


def test_sheet_cli(tmp_path):
    import numpy as np
    from kusefont.cli import main
    from kusefont.io_utils import imread, read_json
    from kusefont.strokes import KIND_COLORS, TOME

    source = tmp_path / "入力.json"
    sheet = tmp_path / "結果.png"
    report = tmp_path / "測定.json"
    stroke = FakeHand(end_speed_ratio=0.4).phone_stroke()
    write_json(source, {"format": "kusefont-phone", "chars": {"い": {"strokes": [stroke, stroke]}}})
    main(["phone-stats", str(source), "--sheet", str(sheet), "--out", str(report)])
    assert read_json(report)["stats"]["tome"]["count"] == 2
    assert np.any(np.all(imread(sheet) == KIND_COLORS[TOME], axis=2))
    with pytest.raises(SystemExit):
        main(["phone-stats", str(source), "--sheet", str(sheet), "--out", str(sheet)])


def test_hook_visibility(tmp_path):
    from kusefont.hooks import PhoneEndings

    pts = FakeHand.realistic(hook_angle_deg=135).phone_stroke()
    assert measure_end(pts, pen=.11)["kind"] == "unknown"
    assert measure_end(FakeHand(hook_angle_deg=80).phone_stroke())["kind"] == "unknown"
    src = tmp_path / "手本.json"
    write_json(src, {"format": "kusefont-phone", "chars": {"い": {"strokes": [pts]}}})
    hooks = PhoneEndings.load(src)
    assert hooks.targets["い"][0][2] == pytest.approx([.07071, -.07071], abs=.001)


def test_tip_strength_and_safety():
    import numpy as np
    import pathops
    from kusefont.hooks import warp_tip

    path = pathops.Path()
    path.moveTo(0, 0)
    path.lineTo(0, 100)
    path.lineTo(100, 100)
    path.lineTo(100, 0)
    path.close()
    center, delta = np.array([100, 100]), np.array([40, 0])
    assert warp_tip(path, center, delta, 32, 0) is path
    assert warp_tip(path, center, delta, 32, .5).bounds[2] == pytest.approx(104)
    assert warp_tip(path, center, delta, 32).bounds[2] == pytest.approx(108)
    assert warp_tip(path, center, delta, 100) is path
    assert path.bounds[2] == 100


def test_hook_font_build(tmp_path):
    from pathlib import Path
    import numpy as np
    from kusefont.builder import build_font
    from kusefont.fonts import list_faces, render_glyph
    from kusefont.hooks import PhoneEndings
    from kusefont.style import StyleEstimate, StyleParams

    font = Path(__file__).resolve().parents[1] / "fonts/KleeOne/KleeOne-Regular.ttf"
    if not font.exists():
        pytest.skip("Klee One がありません")
    face = list_faces(font)[0]
    hooks = PhoneEndings({"い": [["hane", [.42, .59], [.09, -.09]]]})

    def build(name, strength):
        out = build_font(face, StyleEstimate(StyleParams()), tmp_path / f"{name}.ttf",
                         name, charset="いあ", strength=strength, phone_endings=hooks)
        return list_faces(out)[0]

    after = build("HookAfter", 1)
    assert hooks.applied == {"い": ["hane"]}
    before = build("HookBefore", 0)
    assert hooks.applied == {}
    assert np.array_equal(render_glyph(before, "あ"), render_glyph(after, "あ"))
    assert not np.array_equal(render_glyph(before, "い"), render_glyph(after, "い"))
    # 同じパスで作り直しても前の描画が残らない。
    rebuilt = build("HookBefore", 1)
    assert np.array_equal(render_glyph(rebuilt, "い"), render_glyph(after, "い"))


def test_track_tip_without_new_endpoint():
    import numpy as np
    from kusefont.evaluate import track_tip

    before = np.zeros((256, 256), np.uint8)
    before[120:131, 90:130] = 255
    after = np.roll(before, (4, -6), axis=(0, 1))
    dx, dy, score = track_tip(before, after, .5, .5)
    assert (dx * 256, dy * 256) == (-6, 4)
    assert score > .99
    assert track_tip(before, before, .5, .5)[:2] == (0., 0.)
    assert track_tip(before, after, .1, .1) is None
    assert track_tip(before, np.zeros_like(before), .5, .5) is None


def test_phone_directions(tmp_path):
    from kusefont.hooks import PhoneEndings

    strokes = [FakeHand.realistic(end_speed_ratio=r).phone_stroke() for r in (.4, 1)]
    src = tmp_path / "方向.json"
    write_json(src, {"format": "kusefont-phone", "chars": {"字": {"strokes": strokes}}})
    assert not PhoneEndings.load(src, hooks_only=True).targets
    targets = PhoneEndings.load(src).targets["字"]
    assert [kind for kind, _, _ in targets] == ["tome", "harai"]
    for _, _, vector in targets:
        assert vector == pytest.approx([0., .08])


@pytest.mark.parametrize("kind", ["tome", "harai"])
def test_terminal_direction_and_ambiguous_match(monkeypatch, kind):
    import numpy as np
    import pathops
    from fontTools.misc.transform import Transform
    from kusefont import hooks
    from kusefont.config import BASELINE_RATIO
    from kusefont.strokes import Endpoint
    from kusefont.transform import GlyphFrame

    path = pathops.Path()
    path.moveTo(100, 350)
    path.lineTo(100, 410)
    path.lineTo(500, 410)
    path.lineTo(500, 350)
    path.close()
    tip = [.5, BASELINE_RATIO - .38]
    e = Endpoint(*tip, kind, .5, 0., 0., .06, end_vector=(.08, 0.))
    monkeypatch.setattr(hooks, "render_glyph", lambda *args: None)
    monkeypatch.setattr(hooks, "detect_endpoints", lambda _: ([e], None))
    targets = [[kind, tip, [.08, .015]]]
    adjust = hooks.PhoneEndings({"字": targets})
    args = ("字", path, None, GlyphFrame(1000, 1000, 380), 1., 1., Transform())
    result = adjust.apply(*args)
    assert result is not path
    assert result.points[:2] == path.points[:2]
    assert result.points[2][1] < 410
    assert np.linalg.norm(np.subtract(result.points[2], result.points[3])) == pytest.approx(60)
    targets.append(targets[0])
    assert adjust.apply(*args) is path


def test_compare_labels():
    from kusefont.phone import compare_labels

    kinds = ["tome", "harai", "unknown", "hane", "tome"]
    report = {"strokes": [dict(char="字", stroke=n, kind=k) for n, k in enumerate(kinds, 1)]
              + [dict(char="外", stroke=1, kind="tome")]}
    check = compare_labels(report, {"字": ["tome", "tome", "harai", "hane", None]})
    assert check["total"] == 4
    assert check["matrix"]["tome"] == {"tome": 1, "hane": 0, "harai": 1, "unknown": 0}
    assert check["agreement"] == pytest.approx(2 / 3)
    assert check["coverage"] == pytest.approx(3 / 4)
    assert check["per_kind"]["harai"]["recall"] == 0
    assert check["per_kind"]["hane"]["precision"] == 1
    assert [(m["stroke"], m["truth"], m["detected"]) for m in check["mismatches"]] == \
        [(2, "tome", "harai"), (3, "harai", "unknown")]
    # 正解ファイルより画数が多い字は数えて除外する
    assert compare_labels(report, {"字": ["tome"]})["missing"] == 4


@pytest.mark.parametrize("doc", [{"format": "kusefont-phone", "labels": {}},
                                 {"format": "kusefont-phone-labels", "labels": {"字": ["とめ"]}},
                                 {"format": "kusefont-phone-labels", "labels": {"二字": ["tome"]}}])
def test_bad_labels(tmp_path, doc):
    from kusefont.phone import load_labels

    path = tmp_path / "正解.json"
    write_json(path, doc)
    with pytest.raises(ValueError):
        load_labels(path)


def test_labels_cli(tmp_path, capsys):
    from kusefont.cli import main
    from kusefont.io_utils import read_json

    source, labels, out = tmp_path / "入力.json", tmp_path / "正解.json", tmp_path / "測定.json"
    stroke = FakeHand(end_speed_ratio=0.4).phone_stroke()
    write_json(source, {"format": "kusefont-phone", "chars": {"い": {"strokes": [stroke, stroke]}}})
    write_json(labels, {"format": "kusefont-phone-labels", "labels": {"い": ["tome", "harai"]}})
    main(["phone-stats", str(source), "--labels", str(labels), "--out", str(out),
          "--sheet", str(tmp_path / "結果.png")])
    assert "い2（はらい→とめ）" in capsys.readouterr().out
    assert read_json(out)["labels"]["agreement"] == pytest.approx(0.5)
    with pytest.raises(SystemExit):
        main(["phone-stats", str(source), "--labels", str(labels), "--out", str(labels)])


def test_sample_labels_match_strokes():
    """同梱の正解の下書きが、スマホのサンプルと字・画数で対応していること。"""
    from pathlib import Path

    from kusefont.io_utils import read_json
    from kusefont.phone import load_labels

    root = Path(__file__).resolve().parents[1] / "samples"
    if not (root / "phone_20261218_labels.json").exists() or not (root / "phone_20261218.json").exists():
        pytest.skip("samples にスマホのサンプルと正解がありません（git 管理外）")
    labels = load_labels(root / "phone_20261218_labels.json")
    chars = read_json(root / "phone_20261218.json")["chars"]
    assert {ch: len(v) for ch, v in labels.items()} == {ch: len(v["strokes"]) for ch, v in chars.items()}


@pytest.mark.parametrize("slant, ratio, kind", [(40, 0.4, "harai"), (40, 1.0, "harai"), (0, 0.4, "tome"),
                                                (-40, 0.4, "tome"), (75, 0.4, "harai")])
def test_left_falling_is_harai(slant, ratio, kind):
    """終端で減速しても、左下へ向かう画ははらい。右下や真下への画は速度で判定する。"""
    hand = FakeHand.realistic(phone_slant_deg=slant, end_speed_ratio=ratio, hook_length=0.0)
    result = measure_end(hand.phone_stroke())
    assert result["kind"] == kind
    if kind == "harai":
        x, y = result["end_vector"]
        assert x < 0 < y


def test_dot_is_tome():
    """記入枠の 0.15 未満の画は点としてとめ。動いていないタップは保留。"""
    dot = [[0.5, 0.5, 0], [0.52, 0.53, 30], [0.54, 0.57, 60]]
    assert measure_end(dot)["kind"] == "tome"
    assert measure_end([[0.5, 0.5, 0], [0.505, 0.5, 30]])["kind"] == "unknown"


def _model_strokes(ch, speed_tail=1.0):
    """筆順の手本の点列を、そのまま書いた筆跡（[x, y, t]、字面 0.1〜0.9）にする。"""
    from kusefont import hitsujun
    strokes, t = [], 0.0
    for _, pts in hitsujun._table()[ch]:
        q = pts / 100 * 0.8 + 0.1
        seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        u = np.linspace(0, s[-1], 30)
        xy = np.c_[np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])]
        dt = np.full(30, 20.0)
        dt[24:] *= speed_tail  # 終わりの速さ（大きいほど遅い）
        times = t + np.cumsum(dt)
        t = times[-1] + 200
        strokes.append(np.c_[xy, times].tolist())
    return strokes


def test_expected_endings_follow_model():
    from kusefont.phone import HARAI, TOME, expected_endings
    # ン：点はとめ、払い上げははらい
    kinds = [k for k, _ in expected_endings("ン", _model_strokes("ン"))]
    assert kinds == [TOME, HARAI]
    # 濁点付きは使わない
    assert all(k is None for k, _ in expected_endings("ガ", _model_strokes("カ")))


def test_unknown_filled_from_model_and_continuation_is_tome():
    from kusefont.phone import HARAI, TOME, apply_standard
    strokes = [[[0.2, 0.5, 0], [0.5, 0.5, 50], [0.8, 0.5, 100]],      # 右へ
               [[0.95, 0.53, 300], [0.95, 0.9, 400]]]                 # 1 画目の終端の向きの先から
    rows = [dict(kind="unknown"), dict(kind=HARAI)]
    apply_standard(rows, [(TOME, "t"), (None, None)], strokes)
    assert rows[0]["kind"] == TOME and rows[0]["standard"]
    rows = [dict(kind=HARAI), dict(kind=HARAI)]
    apply_standard(rows, [(None, "h"), (None, None)], strokes)
    assert rows[0]["kind"] == TOME and rows[0]["continued"]
    # 手本ではらいの画、次の画と逆向きの画は、書き手の判定のまま
    rows = [dict(kind=HARAI)]
    apply_standard(rows, [(HARAI, "r")], strokes[:1] + [[[0.1, 0.5, 300], [0.1, 0.9, 400]]])
    assert rows[0]["kind"] == HARAI and "continued" not in rows[0]
