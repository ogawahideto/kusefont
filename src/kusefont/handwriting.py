"""Windows の記入帳から、可読性を重視したフォントと見本を作る。"""
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from . import config, matching
from . import warp as _warp
from .fonts import discover_fonts, has_glyph, suits_japanese
from .io_utils import imwrite
from .pipeline import Project

# 書いた字の中の形（角・曲がり・画の配置）をどれだけ手書きに寄せるか（warp.py）。書いた字にだけ効く
WARP_STRENGTH = 1.0
# 書いていない字に、書いた字に共通する配置の癖（字種ごとの平均変位場）をどれだけ当てるか
SHAPE_STRENGTH = 1.0
# 書いていない漢字の部品に、同じ形の部品を持つ書いた漢字のずれをどれだけ移すか（parts.py）
PART_STRENGTH = 1.0

# 太さ違いのセット：(スタイル名, usWeightClass, 線の太さ（em 比）)。
# 線の太さは筆記具や画面で決まり、書き手の癖ではないので、手書きからは測らず段階を用意する。
WEIGHTS = [
    ("Light", 300, .040),
    ("Regular", 400, .055),
    ("Medium", 500, .070),
    ("Bold", 700, .090),
]


def readable_defaults(project: Project):
    """揺らぎ・角の丸めを控えめにし、字形の癖（傾き・大きさ・縦横比・位置）は強めに反映する。
    太さは WEIGHTS で段階ごとに決めるので、ここでの weight_delta は単体で作るときにだけ効く。"""
    est = project.estimate
    g = est.global_params
    limit = min(.006, est.base_stroke_width * .08)
    est.set_global(replace(g, weight_delta=float(np.clip(g.weight_delta, -limit, limit)),
                           jitter=min(.001, g.jitter), round_out=min(.008, g.round_out),
                           round_in=min(.008, g.round_in)))
    project.strength = 1.0
    project.per_char_blend = .6
    project.charset = "jis1"


def specimen(font_path: Path, dest: Path):
    """実際の出力フォントで文章・小さい字・濁点・数字を確認する。"""
    paper = Image.new("RGB", (1360, 810), "#f7f5ee")
    draw = ImageDraw.Draw(paper)
    def line(y, size, text, color="#19293a"):
        face = ImageFont.truetype(str(font_path), size)
        draw.text((65, y), text, fill=color, font=face, anchor="lt")
    line(56, 24, "KuseFont     /     " + font_path.stem, "#2e736a")
    line(120, 76, "いつもの字で、手紙を書く。")
    draw.line((65, 239, 1295, 239), fill="#b9c7bf", width=2)
    line(286, 45, "春の光が窓に差し込み、机の上のノートを照らす。")
    line(364, 36, "今日は駅前のパン屋さんで、焼きたてのクロワッサンを買いました。")
    line(441, 26, "午後3時に図書館で待ち合わせ。帰り道には、少し遠回りして公園を歩こう。")
    draw.line((65, 516, 1295, 516), fill="#b9c7bf", width=2)
    line(565, 45, "あいうえお　かきくけこ　さしすせそ　がぎぐげご")
    line(639, 42, "アイウエオ　ツシソン　東京　国語　永遠　曜日　機械")
    line(713, 36, "Aa Bb Cc   Handwriting   0123456789   １２３４５　「春」")
    imwrite(dest, np.asarray(paper)[:, :, ::-1].copy())


def create(source: Path, root: Path, fonts: Path, family: str, log=print) -> Path:
    project = Project(root, family_name=family)
    n = project.import_scans([source])
    for warning in project.warnings:
        log(warning)
    if n < 3:
        raise ValueError("記入帳の JSON に読み取れる字が 3 字以上必要です。")
    log(f"{n} 字を読み込みました。ベースを選んでいます。")
    candidates = [f for f in discover_fonts([fonts]) if suits_japanese(f) and f.style in ("Regular", "Medium")]
    complete = [f for f in candidates if all(has_glyph(f, c) for c in config.CHARSETS["jis1"])]
    ranked = matching.choose_base(project.glyphs, complete or candidates, shortlist=4) if candidates else []
    if not ranked:
        raise ValueError("利用可能な日本語フォントがありません。scripts/get_fonts.ps1 で取得してください。")
    project.base = ranked[0].face
    log(f"ベースは {project.base.label}。手書きの特徴を解析しています。")
    project.analyze()
    readable_defaults(project)
    project.save()
    est = project.estimate
    # Regular を先に作り、手書きに寄せる変形（どの字に使い、どう動かすか）を他の太さでも同じにする
    # （太さごとに計算すると、線の太さで変位が変わり、同じ字が太さによって違う形になる）
    order = sorted(range(len(WEIGHTS)), key=lambda k: WEIGHTS[k][0] != "Regular")
    outs: list[Path | None] = [None] * len(WEIGHTS)
    warp_fields = None
    for n, k in enumerate(order):
        style, weight_class, stroke = WEIGHTS[k]
        def progress(i, total, style=style, n=n):
            if i % 1000 == 0 or i == total:
                log(f"{style}（{n + 1}/{len(WEIGHTS)}）生成中　{i} / {total}")
        outs[k] = project.build(root / f"{family}-{style}.ttf", progress,
                                weight=(stroke - est.base_stroke_width) / 2,
                                style_name=style, weight_class=weight_class,
                                warp_strength=WARP_STRENGTH, shape_strength=SHAPE_STRENGTH,
                                part_strength=PART_STRENGTH, warp_fields=warp_fields)
        if warp_fields is None:
            warp_fields = dict(_warp.FIELDS)
        for warning in project.warnings:
            log(f"{style}: {warning}")
    missing = "".join(c for c in config.CHARSETS["jis1"] if not has_glyph(project.base, c))
    if missing:
        log("ベース未収録のため対象外　" + missing)
    regular = outs[[w[0] for w in WEIGHTS].index("Regular")]
    specimen(regular, root / "sample.png")
    weights_specimen(outs, root / "weights.png")
    return regular


def weights_specimen(fonts: list[Path], dest: Path):
    """太さ違いを同じ文で並べる。"""
    paper = Image.new("RGB", (1360, 110 + 120 * len(fonts)), "#f7f5ee")
    draw = ImageDraw.Draw(paper)
    label = ImageFont.truetype(str(fonts[0]), 24)
    draw.text((65, 40), "太さ違い", fill="#2e736a", font=label)
    for i, f in enumerate(fonts):
        y = 100 + 120 * i
        draw.text((65, y + 30), f.stem.rsplit("-", 1)[-1], fill="#2e736a", font=label)
        draw.text((230, y), "いつもの字で、手紙を書く。Aa 123", fill="#19293a",
                  font=ImageFont.truetype(str(f), 64))
    imwrite(dest, np.asarray(paper)[:, :, ::-1].copy())
