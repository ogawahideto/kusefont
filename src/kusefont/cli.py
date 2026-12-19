"""コマンドライン版。GUI と同じ処理を呼ぶので、開発時の動作確認にも使う。

例（PowerShell）:
    kusefont template out\\template
    kusefont demo --font fonts\\NotoSansJP-Regular.ttf --out out\\demo --realistic
    kusefont import  myproj scans\\p1.jpg scans\\p2.jpg
    kusefont match   myproj --fonts fonts
    kusefont analyze myproj --font fonts\\ZenMaruGothic-Regular.ttf
    kusefont build   myproj --name "MyHand" --out out\\MyHand.ttf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import config
from .fonts import FontFace, list_faces
from .io_utils import imwrite
from .pipeline import Project
from .simulate import FakeHand, fake_scan
from .template import generate_template, paginate


def _face(path: str, index: int) -> FontFace:
    faces = list_faces(path)
    if not faces:
        sys.exit(f"フォントを開けません: {path}")
    face = faces[min(index, len(faces) - 1)]
    if not face.license_ok:
        print(f"警告: {face.label} はオープンライセンス（OFL 等）と判定できませんでした。"
              "改変・配布できるか必ず確認してください。", file=sys.stderr)
    return face


def _project(path: str) -> Project:
    p = Path(path)
    return Project.load(p) if (p / "project.json").exists() else Project(p)


def _progress(i: int, n: int) -> None:
    print(f"\r  {i}/{n} グリフ", end="", flush=True)
    if i == n:
        print()


def cmd_template(a) -> None:
    for p in generate_template(a.out):
        print(p)


def cmd_import(a) -> None:
    proj = _project(a.project)
    n = proj.import_scans(a.images)
    for w in proj.warnings:
        print("警告:", w)
    proj.save()
    print(f"{n} 文字を取り込みました（合計 {len(proj.glyphs)} 文字）")


def cmd_import_font(a) -> None:
    faces = list_faces(a.font)
    if not faces:
        sys.exit(f"フォントを開けません: {a.font}")
    proj = _project(a.project)
    n = proj.import_font(faces[min(a.index, len(faces) - 1)])
    proj.save()
    print(f"{n} 文字を手本フォントから取り込みました")


def cmd_match(a) -> None:
    proj = _project(a.project)
    def prog(i, n):
        print(f"\r  候補 {i}/{n} に癖を適用して比較中", end="", flush=True)
        if i == n:
            print()

    results = proj.suggest_bases(a.fonts, quick=a.quick, progress=None if a.quick else prog)
    print("変形後  静的   フォント")
    for r in results[:a.top]:
        synth = f"{r.synth_score:6.3f}" if r.synth_score is not None else "     -"
        print(f"{synth} {r.score:6.2f}  {r.face.label:40s} {Path(r.face.path).name}")


def cmd_analyze(a) -> None:
    proj = _project(a.project)
    proj.base = _face(a.font, a.index)
    est = proj.analyze()
    proj.save()
    print(f"解析に使った文字: {len(est.used_chars)}")
    print(json.dumps(est.global_params.to_dict(), ensure_ascii=False, indent=2))


def cmd_build(a) -> None:
    proj = _project(a.project)
    proj.family_name = a.name or proj.family_name
    proj.strength = a.strength
    proj.charset = a.charset
    if a.spacing is not None:
        proj.letter_spacing = a.spacing
    hooks = None
    source = a.phone_hooks or a.phone_ends
    if source:
        from .hooks import PhoneEndings
        if Path(source).resolve() == Path(a.out).resolve():
            sys.exit("筆跡と出力には別のファイルを指定してください。")
        try:
            hooks = PhoneEndings.load(Path(source), hooks_only=bool(a.phone_hooks))
        except (ValueError, OSError) as exc:
            sys.exit(str(exc))
    directions = proj.direction_profile() if a.directions else None
    if directions:
        from .directions import describe
        print(describe(directions, a.directions == "both"))
    out = proj.build(a.out, _progress, phone_endings=hooks,
                     directions=directions, direction_width=a.directions == "both")
    if hooks:
        print(hooks.summary())
        print("未適用（対応不明・範囲外など）", "".join(sorted(set(hooks.targets) - set(hooks.applied))) or "なし")
    proj.save()
    print(out)


def cmd_bench(a) -> None:
    """手書き風フォントを正解にして、癖の転写でどれだけ近づくかを測る。

    --base を指定すればそのフォントで、--pool を指定すれば候補一式から自動で選んだベースで測る。
    --pool では手本と同じファミリーを候補から除く（自分自身を選んでしまうため）。
    """
    from .evaluate import bench
    from .fonts import discover_fonts, suits_japanese
    from .matching import choose_base

    if not a.base and not a.pool:
        sys.exit("--base か --pool のどちらかを指定してください。")
    fixed = _face(a.base, a.index) if a.base else None
    pool = [f for f in discover_fonts(a.pool) if suits_japanese(f)] if a.pool else []
    results = []
    for f in a.targets:
        faces = list_faces(f)
        if not faces:
            print(f"スキップ（開けません）: {f}")
            continue
        target = faces[0]
        base = fixed
        if base is None:
            key = _norm(target.family)
            cands = [c for c in pool if key not in _norm(c.family) and _norm(c.family) not in key]
            proj = Project(Path("."))
            proj.import_font(target)
            base = choose_base(proj.glyphs, cands, proj.sidebearings)[0].face
            print(f"[{target.family}] 自動選定したベース: {base.label}")
        r = bench(target, base, strength=a.strength, per_char_blend=a.blend, directions=a.directions)
        results.append(r)
        print(r.line())
    if results:
        gain = np.mean([r.after_iou - r.before_iou for r in results])
        after = np.mean([r.after_iou for r in results])
        print(f"平均: 重なり（変形後） {after:.3f}  改善 {gain:+.3f}")
        fw = [np.mean([getattr(r, k) for r in results]) for k in ("before_fw_sb_err", "after_fw_sb_err")]
        print(f"平均: 全角の余白誤差 {fw[0]:.3f} → {fw[1]:.3f} em")


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum()).replace("knsw", "")


def cmd_holdout(a) -> None:
    from .evaluate import holdout

    proj = _project(a.project)
    if not 1 <= a.runs <= 100:
        sys.exit("分割回数は 1〜100 の範囲で指定してください。")
    scores = []
    for seed in range(a.seed, a.seed + a.runs):
        try:
            r = holdout(proj, a.count, seed, include_width=a.directions == "both")
        except ValueError as exc:
            sys.exit(str(exc))
        if not scores:
            print(f'{r["base"]}  推定 {r["train"]}字  評価 {a.count}字（字面を正規化）')
        before, after = r["normal"], r["directional"]
        values = [before["iou"], after["iou"], before["chamfer"], after["chamfer"]]
        scores.append(values)
        print(f'{seed} {r["test"]}  重なり {values[0]:.5f} → {values[1]:.5f}'
              f'  輪郭距離 {values[2]:.5f} → {values[3]:.5f}')
    a0, a1, d0, d1 = np.mean(scores, axis=0)
    print(f"平均　重なり {a0:.5f} → {a1:.5f}  輪郭距離 {d0:.5f} → {d1:.5f}")


def cmd_phone_stats(a) -> None:
    from .io_utils import write_json
    from .phone import analyze_phone, compare_labels, load_labels, phone_sheet
    from .strokes import KIND_LABELS, detect_endpoints, summarize
    from .fonts import render_glyph

    used = {Path(p).resolve() for p in [a.source, *a.compare, *([a.labels] if a.labels else [])]}
    for dest in (a.out, a.sheet):
        if dest:
            path = Path(dest).resolve()
            if path in used:
                sys.exit("入力と各出力にはそれぞれ別のファイルを指定してください。")
            used.add(path)
    if a.sheet and Path(a.sheet).suffix.lower() != ".png":
        sys.exit("確認シートの出力先には .png を指定してください。")
    try:
        traces = {}
        report = analyze_phone(Path(a.source), traces=traces)
        labels = load_labels(Path(a.labels)) if a.labels else None
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    chars = sorted({row["char"] for row in report["strokes"]})
    print(f"{len(chars)}字 {len(report['strokes'])}画　候補 / 件数 / 速度比 / はね角度（度） / 長さ（枠比）の中央値")
    for kind, stat in report["stats"].items():
        print(KIND_LABELS.get(kind, "保留"), stat["count"], fmt(stat["speed_ratio"]),
              fmt(stat["hook_deg"]), fmt(stat["hook_len"]))
    for path in a.compare:
        faces = list_faces(path)
        face = next((f for f in faces if f.style == "Regular"), None) or _face(path, 0)
        cmap = face_cmap(face)
        ends = [e for ch in chars if ord(ch) in cmap for e in detect_endpoints(render_glyph(face, ch))[0]]
        stats = summarize(ends)
        print(face.label, "画像の端点", stats.counts, "はね角度（度）", fmt(stats.hane_angle),
              "長さ（em）", fmt(stats.hane_len), "はらい線幅比", fmt(stats.harai_taper))
    check = None
    if labels is not None:
        check = report["labels"] = compare_labels(report, labels)
        _print_label_check(check)
    if a.out:
        write_json(a.out, report)
    if a.sheet:
        imwrite(a.sheet, phone_sheet(report, traces, check and check["mismatches"]))
        print(a.sheet)


def _print_label_check(check: dict) -> None:
    from .strokes import KIND_LABELS

    def pct(value):
        return "—" if value is None else f"{value:.0%}"

    names = {**KIND_LABELS, "unknown": "保留"}
    print(f"正解との比較　{check['total']}画　一致率 {pct(check['agreement'])}（保留を除く）"
          f"　判定できた割合 {pct(check['coverage'])}")
    print("正解＼判定", *(names[k] for k in next(iter(check["matrix"].values()))), "　適合率 再現率")
    for truth, row in check["matrix"].items():
        stat = check["per_kind"][truth]
        print(f"{names[truth]:　<5}", *row.values(), f"　{pct(stat['precision'])} {pct(stat['recall'])}")
    if check["missing"]:
        print(f"正解ファイルより画数が多い字があります（{check['missing']}画を除外）")
    wrong = [f"{m['char']}{m['stroke']}（{names[m['truth']]}→{names[m['detected']]}）" for m in check["mismatches"]]
    print("違い", "、".join(wrong) or "なし")


def cmd_strokes(a) -> None:
    """とめ・はね・はらい・鋭い角の検出結果を色分けしたシートを書き出す。"""
    from .fonts import render_glyph
    from .strokes import overlay_sheet

    src = Path(a.source)
    if src.is_dir():
        glyphs, title = _project(str(src)).glyphs, f"プロジェクト: {src.name}"
    else:
        face = _face(str(src), a.index)
        glyphs = {c: render_glyph(face, c) for c in a.chars if ord(c) in face_cmap(face)}
        title = f"フォント: {face.label}"
    if not glyphs:
        sys.exit("字形がありません。")
    imwrite(a.out, overlay_sheet(glyphs, a.chars, cols=a.cols, title=title))
    print(a.out)


def face_cmap(face):
    from .fonts import open_font
    return open_font(face.path, face.index).getBestCmap()


def cmd_demo(a) -> None:
    """合成スキャン → 取り込み → 解析 → 書き出し までを一気に実行する。"""
    out = Path(a.out)
    face = _face(a.font, a.index)
    kw = dict(slant_deg=a.slant, rise_deg=a.rise, thicken_px=a.thicken, seed=a.seed)
    hand = FakeHand.realistic(**kw) if a.realistic else FakeHand(**kw)
    scans = []
    for i in range(len(paginate(config.TEMPLATE_CHARS))):
        fp = out / "scans" / f"fake_p{i + 1}.png"
        imwrite(fp, fake_scan(face, hand, i))
        scans.append(fp)
    proj = Project(out / "project", family_name="KuseDemo", charset=a.charset)
    print(f"取り込み: {proj.import_scans(scans)} 文字")
    proj.base = face
    est = proj.analyze()
    print("与えた癖:", hand)
    print("推定結果:", json.dumps(est.global_params.to_dict(), indent=2))
    proj.save()
    print(proj.build(out / "KuseDemo.ttf", _progress))


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows コンソール（cp932）対策
    ap = argparse.ArgumentParser(prog="kusefont", description="手書きの癖からフォントを作る")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("template", help="記入シート（PDF/PNG）を出力")
    s.add_argument("out")
    s.set_defaults(func=cmd_template)

    s = sub.add_parser("import", help="スキャン画像を取り込む")
    s.add_argument("project")
    s.add_argument("images", nargs="+")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("import-font", help="手書き風フォントを手本として取り込む（スキャンの代わり）")
    s.add_argument("project")
    s.add_argument("font")
    s.add_argument("--index", type=int, default=0)
    s.set_defaults(func=cmd_import_font)

    s = sub.add_parser("match", help="近いベースフォントを探す")
    s.add_argument("project")
    s.add_argument("--fonts", nargs="+", default=["fonts"])
    s.add_argument("--top", type=int, default=5)
    s.add_argument("--quick", action="store_true", help="静的特徴だけで並べる（速いが精度は落ちる）")
    s.set_defaults(func=cmd_match)

    s = sub.add_parser("analyze", help="ベースフォントを決めて癖を推定")
    s.add_argument("project")
    s.add_argument("--font", required=True)
    s.add_argument("--index", type=int, default=0, help="TTC 内のフェイス番号")
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("build", help="フォントを書き出す")
    s.add_argument("project")
    s.add_argument("--out", required=True)
    s.add_argument("--name")
    s.add_argument("--strength", type=float, default=1.0)
    s.add_argument("--charset", default="basic", help="basic / latin / kana / all / latin+kana / 任意の文字列")
    s.add_argument("--spacing", type=float, help="字間を広げる量（em 比。例: 0.08）")
    s.set_defaults(func=cmd_build)
    endings = s.add_mutually_exclusive_group()
    endings.add_argument("--phone-hooks", help="スマホ JSON から同じ字のはねを調整する（試験機能）")
    endings.add_argument("--phone-ends", help="スマホ JSON からはねと、とめ・はらいの向きを調整する（試験機能）")
    s.add_argument("--directions", choices=["angles", "both"],
                   help="全角字の画の向き別に角度を補正。both は線幅も補正（紙向け）")

    s = sub.add_parser("bench", help="手書き風フォントを正解にして精度を測る")
    s.add_argument("targets", nargs="+", help="手本にする手書き風フォント")
    s.add_argument("--base", help="ベースを固定する場合のフォント")
    s.add_argument("--pool", nargs="+", help="ベースを自動選定する場合の候補フォルダ（例: fonts）")
    s.add_argument("--index", type=int, default=0)
    s.add_argument("--strength", type=float, default=1.0)
    s.add_argument("--blend", type=float, default=0.5)
    s.add_argument("--directions", choices=["angles", "both"], help="向き別に角度のみ、または角度と線幅を補正")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("holdout", help="手本の一部を取り置き、向き別の補正を未記入字で評価する")
    s.add_argument("project", help="ベース指定済みのプロジェクト")
    s.add_argument("--count", type=int, default=9, help="評価に使う字数")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--runs", type=int, default=1, help="分割回数")
    s.add_argument("--directions", choices=["angles", "both"], default="angles")
    s.set_defaults(func=cmd_holdout)

    s = sub.add_parser("phone-stats", help="スマホの筆跡から終筆の候補を測る")
    s.add_argument("source")
    s.add_argument("--compare", nargs="+", default=[], help="同じ文字の端点を測るフォント")
    s.add_argument("--out", help="画ごとの測定結果を保存する JSON")
    s.add_argument("--sheet", help="筆跡に終筆候補と画番号を重ねた確認シート（PNG）")
    s.add_argument("--labels", help="目視で付けた終筆の正解（JSON）。判定との一致を表にする")
    s.set_defaults(func=cmd_phone_stats)

    s = sub.add_parser("strokes", help="とめ・はね・はらいの検出結果をシートに書き出す")
    s.add_argument("source", help="プロジェクトフォルダ、またはフォントファイル")
    s.add_argument("--out", default="out/strokes.png")
    s.add_argument("--chars", default=config.KANJI_PROBE + config.KATAKANA_PROBE)
    s.add_argument("--cols", type=int, default=10)
    s.add_argument("--index", type=int, default=0)
    s.set_defaults(func=cmd_strokes)

    s = sub.add_parser("demo", help="合成データで全工程を試す（紙不要）")
    s.add_argument("--font", required=True)
    s.add_argument("--index", type=int, default=0)
    s.add_argument("--out", default="out/demo")
    s.add_argument("--slant", type=float, default=8.0)
    s.add_argument("--rise", type=float, default=3.0)
    s.add_argument("--thicken", type=int, default=2)
    s.add_argument("--charset", default="basic")
    s.add_argument("--realistic", action="store_true", help="字ごとのばらつき・線のうねり・筆圧を加える")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_demo)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
