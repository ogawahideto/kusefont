"""同じ設定で終筆の調整だけを変えた TTF を比較する。出力は左から調整前・調整後・差分。"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from kusefont.evaluate import track_tip
from kusefont.fonts import has_glyph, list_faces, render_glyph
from kusefont.io_utils import imwrite
from kusefont.strokes import KIND_LABELS, START, detect_endpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--chars", required=True, help="比較する文字列")
    parser.add_argument("--out", type=Path, default=Path("out/ends_diff.png"))
    args = parser.parse_args()
    if args.out.suffix.lower() != ".png" or args.out.resolve() in {args.before.resolve(), args.after.resolve()}:
        parser.error("出力先には入力とは別の PNG を指定してください。")
    faces = []
    for path in (args.before, args.after):
        candidates = list_faces(path)
        if not candidates:
            parser.error(f"フォントを読めません: {path}")
        faces.append(candidates[0])
    chars = list(dict.fromkeys(args.chars))
    if not 1 <= len(chars) <= 32:
        parser.error("一度に比較する文字は 1〜32 字です。")
    rows = []
    for ch in chars:
        if not all(has_glyph(face, ch) for face in faces):
            parser.error(f"両方に収録された字を指定してください: {ch}")
        a, b = [render_glyph(face, ch, 512) for face in faces]
        print(f"{ch}  差分 {np.count_nonzero(a != b)} px")
        for end in detect_endpoints(a)[0]:
            if end.kind == START:
                continue
            shift = track_tip(a, b, end.x, end.y)
            if shift:
                dx, dy, score = shift
                print(f"  {KIND_LABELS[end.kind]} ({end.x:.3f}, {end.y:.3f}) "
                      f"右 {dx:+.3f} em  下 {dy:+.3f} em  相関 {score:.3f}")
            else:
                print(f"  {KIND_LABELS[end.kind]} 追跡保留")
        diff = np.full((*a.shape, 3), 255, np.uint8)
        diff[a > 0] = (70, 70, 70)
        diff[a > b] = (20, 40, 220)
        diff[b > a] = (210, 100, 10)
        pair = cv2.cvtColor(255 - np.hstack((a, b)), cv2.COLOR_GRAY2BGR)
        rows.append(cv2.resize(np.hstack((pair, diff)), (960, 320), interpolation=cv2.INTER_AREA))
    imwrite(args.out, np.vstack(rows))


if __name__ == "__main__":
    main()
