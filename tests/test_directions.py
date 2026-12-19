"""画の向き別の測定と局所変形の往復テスト。"""
import numpy as np
import pathops
import pytest
from fontTools.misc.transform import Transform

from kusefont.directions import adjust, correction, residuals, segments
from kusefont.simulate import FakeHand
from kusefont.style import StyleParams
from kusefont.transform import GlyphFrame


@pytest.mark.parametrize("group", range(4))
def test_direction_recovery(group):
    hand = FakeHand(direction_angles=(6, -5, 4, -6), direction_widths=(.07, .04, .065, .035))
    base = segments(FakeHand().direction_sample(group))
    result = residuals(segments(hand.direction_sample(group)), base, StyleParams())
    angle, width = result[group]
    assert angle == pytest.approx(hand.direction_angles[group], abs=.7)
    assert width == pytest.approx(hand.direction_widths[group] - .05, abs=.006)
    assert sum(v is not None for v in result) == 1


def test_direction_no_double_correction():
    user = FakeHand(direction_angles=(6, 0, 0, 0))
    a = segments(user.direction_sample(0))
    b = segments(FakeHand().direction_sample(0))
    angle, _ = residuals(a, b, StyleParams(rise_deg=6))[0]
    assert abs(angle) < .5
    assert correction([[10, .02]] * 4)["turn"] == 0
    assert correction([[10, .02]] * 20)["turn"] == 3
    assert correction([[10, .02]] * 20)["thickness"] == .008
    assert segments(np.zeros((192, 192), np.uint8)) == []


def test_direction_realistic():
    values = []
    for seed in range(12):
        sample = FakeHand.realistic(direction_angles=(6, 0, 0, 0), seed=seed).direction_sample(0)
        v = residuals(segments(sample), segments(FakeHand().direction_sample(0)), StyleParams())[0]
        if v is not None:
            values.append(v)
    stats = correction(values)
    assert stats["count"] >= 5
    assert stats["angle"] == pytest.approx(6, abs=2.5)
    assert 0 < stats["turn"] < 6


def test_local_adjustment():
    path = pathops.Path()
    path.moveTo(140, 355)
    path.lineTo(140, 405)
    path.lineTo(860, 405)
    path.lineTo(860, 355)
    path.close()
    img = FakeHand().direction_sample(0)
    stats = [correction([[3, .005]] * 20)] + [correction([])] * 3
    args = (path, img, GlyphFrame(1000, 1000, 380), Transform(), stats)
    assert adjust(*args, 0, True) is path
    angled = adjust(*args, 1, False)
    wider = adjust(*args, 1, True)
    assert angled.points[0][1] < 355 < angled.points[3][1]
    assert wider.area > angled.area
    assert angled.area == pytest.approx(path.area, rel=.01)


def test_contour_distance():
    from kusefont.evaluate import contour_distance

    a = np.zeros((64, 64), np.uint8)
    a[30, 30] = 1
    b = np.roll(a, (3, 4), axis=(0, 1))
    assert contour_distance(a, a) == 0
    assert contour_distance(a, b) == pytest.approx(5 / 64)
    assert contour_distance(b, a) == contour_distance(a, b)
    assert contour_distance(a, np.zeros_like(a)) == 1


def test_holdout_isolated(tmp_path, monkeypatch):
    from pathlib import Path
    from kusefont.evaluate import holdout
    from kusefont.fonts import list_faces
    from kusefont.pipeline import Project

    file = Path(__file__).resolve().parents[1] / "fonts/KleeOne/KleeOne-Regular.ttf"
    if not file.exists():
        pytest.skip("Klee One がありません")
    face = list_faces(file)[0]
    project = Project(tmp_path, base=face)
    project.import_font(face, "あいうえおかきくけこ")
    seen = set()
    analyze = Project.analyze

    def record(p):
        seen.update(p.glyphs)
        assert set(p.sidebearings) <= set(p.glyphs)
        return analyze(p)

    monkeypatch.setattr(Project, "analyze", record)
    result = holdout(project, 2, 7)
    assert len(seen) == 8 and seen.isdisjoint(result["test"])
    assert project.estimate is None and len(project.glyphs) == 10
    assert not (tmp_path / "project.json").exists()
    assert 0 <= result["directional"]["iou"] <= 1
    with pytest.raises(ValueError):
        holdout(project, 10)
