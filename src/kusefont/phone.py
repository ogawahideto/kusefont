"""スマホの筆跡から終筆の候補を測る。距離は記入枠の一辺を 1 とする。"""
from pathlib import Path

import numpy as np

from .io_utils import read_json
from .strokes import HANE, HARAI, TOME, HANE_ANGLE_DEG, HANE_UP, HANE_SHARP_DEG


def measure_end(points, pen: float = 0.035) -> dict:
    """最後の 20% とその直前の 20% の平均速度を比較する。"""
    unknown = dict(kind="unknown", speed_ratio=None, hook_deg=None, hook_len=None, hook_vector=None,
                   end_vector=None)
    try:
        p = np.asarray(points, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return unknown
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 5 or not np.isfinite(p).all():
        return unknown
    if np.any(np.diff(p[:, 2]) < 0) or np.any(np.abs(p[:, :2]) > 2):
        return unknown
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    length = s[-1]
    if length < 0.08:
        return unknown

    # 同じ時刻にまとめて届く点があるので、隣り合う点の速度は使わない。
    dt = np.diff(np.interp(length * np.array([0.6, 0.8, 1.]), s, p[:, 2]))
    # 長い 1 区間の補間だけで速度一定と判定しない。
    enough = len(np.unique(p[s >= 0.6 * length, 2])) >= 3
    ratio = float(dt[0] / dt[1]) if enough and min(dt) >= 8 else None
    result = dict(unknown, speed_ratio=ratio)

    # 終端付近の各点の前後を同じ距離だけたどり、最も鋭い曲がりを探す。
    idx = np.flatnonzero((length - s >= 0.025) & (length - s <= min(0.25 * length, 0.18)))
    if idx.size:
        step = np.minimum(0.05, length - s[idx])

        def xy(at):
            return np.column_stack([np.interp(at, s, col) for col in p[:, :2].T])

        before = p[idx, :2] - xy(s[idx] - step)
        after = xy(s[idx] + step) - p[idx, :2]
        norm = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
        cos = np.sum(before * after, axis=1) / np.maximum(norm, 1e-9)
        angles = np.where(norm > step**2 * 0.4, np.degrees(np.arccos(cos.clip(-1, 1))), 0)
        i = angles.argmax()
        angle = float(angles[i])
        tail = p[-1, :2] - p[idx[i], :2]
        span = float(length - s[idx[i]])
        if (angle >= HANE_ANGLE_DEG and np.linalg.norm(tail) > span * 0.65
                and (angle >= HANE_SHARP_DEG or -tail[1] > HANE_UP * span)):
            # ペン幅に隠れる戻りや下向きの折れは、とめ・はらいにも振り分けない。
            if np.linalg.norm(tail) < pen or -tail[1] <= 0.08 * span:
                return result
            return dict(result, kind=HANE, hook_deg=angle, hook_len=span, hook_vector=tail.tolist())
    # 線幅は一定なので速度のみからの仮判定。境界付近は保留する。
    if ratio is not None:
        if ratio <= 0.6:
            result["kind"] = TOME
        elif ratio >= 0.9:
            result["kind"] = HARAI
        if result["kind"] != "unknown":
            chord = p[-1, :2] - [np.interp(length - .08, s, col) for col in p[:, :2].T]
            if np.linalg.norm(chord) >= .065:
                result["end_vector"] = chord.tolist()
    return result


def analyze_phone(path: Path, *, traces: dict | None = None) -> dict:
    """確認シート用の座標は測定結果の JSON と分けて返す。"""
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("format") != "kusefont-phone" or not isinstance(doc.get("chars"), dict):
        raise ValueError("スマホ記入ページの JSON を指定してください。")
    pen = doc.get("pen", 0.035)
    if not isinstance(pen, (int, float)) or not 0 < pen < 1:
        raise ValueError("ペン幅が不正です。")
    rows = []
    for ch, item in doc["chars"].items():
        strokes = item.get("strokes") if isinstance(item, dict) else None
        if len(ch) != 1 or not isinstance(strokes, list):
            continue
        for n, points in enumerate(strokes, 1):
            if traces is not None:
                traces[ch, n] = points
            rows.append(dict(char=ch, stroke=n, **measure_end(points, pen)))
    if not rows:
        raise ValueError("ストロークがありません。")
    stats = {}
    for kind in (TOME, HANE, HARAI, "unknown"):
        group = [row for row in rows if row["kind"] == kind]
        stats[kind] = {"count": len(group)}
        for key in ("speed_ratio", "hook_deg", "hook_len"):
            values = [row[key] for row in group if row[key] is not None]
            stats[kind][key] = float(np.median(values)) if values else None
    return {"stats": stats, "strokes": rows}


LABEL_KINDS = (TOME, HANE, HARAI)


def load_labels(path: Path) -> dict[str, list]:
    """目視で付けた終筆の正解を読む。

    形式は {"format": "kusefont-phone-labels", "labels": {"い": ["hane", "tome"], ...}}。
    画番号の順に並べ、迷った画は null にする（評価から外す）。
    """
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("format") != "kusefont-phone-labels" \
            or not isinstance(doc.get("labels"), dict):
        raise ValueError("終筆の正解ファイル（kusefont-phone-labels）を指定してください。")
    labels = {}
    for ch, kinds in doc["labels"].items():
        if len(ch) != 1 or not isinstance(kinds, list) \
                or any(k is not None and k not in LABEL_KINDS for k in kinds):
            raise ValueError(f"「{ch}」の正解が不正です。tome / hane / harai / null で指定してください。")
        labels[ch] = kinds
    return labels


def compare_labels(report: dict, labels: dict[str, list]) -> dict:
    """判定と正解の対応表を作る。保留は外さずに数え、誤りとは分けて示す。

    matrix[正解][判定] が画数。agreement は保留を除いた一致率、coverage は保留でない割合。
    """
    columns = (*LABEL_KINDS, "unknown")
    matrix = {k: dict.fromkeys(columns, 0) for k in LABEL_KINDS}
    mismatches, missing = [], 0
    for row in report["strokes"]:
        kinds = labels.get(row["char"])
        if kinds is None:
            continue
        if row["stroke"] > len(kinds):
            missing += 1
            continue
        truth = kinds[row["stroke"] - 1]
        if truth is None:
            continue
        matrix[truth][row["kind"]] += 1
        if row["kind"] != truth:
            mismatches.append(dict(char=row["char"], stroke=row["stroke"], truth=truth, detected=row["kind"]))
    total = sum(sum(r.values()) for r in matrix.values())
    decided = total - sum(r["unknown"] for r in matrix.values())
    correct = sum(matrix[k][k] for k in LABEL_KINDS)

    def rate(num, den):
        return num / den if den else None

    per_kind = {}
    for k in LABEL_KINDS:
        detected = sum(matrix[t][k] for t in LABEL_KINDS)
        per_kind[k] = dict(truth=sum(matrix[k].values()), detected=detected,
                           precision=rate(matrix[k][k], detected), recall=rate(matrix[k][k], sum(matrix[k].values())))
    return dict(total=total, agreement=rate(correct, decided), coverage=rate(decided, total),
                matrix=matrix, per_kind=per_kind, mismatches=mismatches, missing=missing)


def phone_sheet(report: dict, traces: dict, mismatches: list | None = None) -> np.ndarray:
    """記入順に筆跡を並べ、終点に画番号を付ける。戻り値は BGR。

    mismatches（compare_labels の結果）を渡すと、正解と違う画の番号を黒い輪で囲み、正解の種類を添える。
    """
    from PIL import Image, ImageDraw, ImageFont

    from .fonts import system_label_font_path
    from .strokes import KIND_COLORS, KIND_LABELS

    groups = {}
    for row in report["strokes"]:
        groups.setdefault(row["char"], []).append(row)
    cols, cell = 7, 240
    head = 104 if mismatches is None else 130
    height = head + ((len(groups) + cols - 1) // cols) * cell
    sheet = Image.new("RGB", (cols * cell, height), "#eef2f6")
    draw = ImageDraw.Draw(sheet)
    path = system_label_font_path()

    def font(px):
        return ImageFont.truetype(path, px) if path else ImageFont.load_default(size=px)

    title, label, number = font(28), font(21), font(16)
    ink = "#172f48"
    colors = {k: v[::-1] for k, v in KIND_COLORS.items()}
    colors["unknown"] = (115, 117, 133)
    draw.text((20, 10), f"終筆の候補　{len(groups)}字・{len(report['strokes'])}画", ink, title)
    wrong = {(m["char"], m["stroke"]): m["truth"] for m in mismatches or []}
    draw.text((20, 57), "丸の数字は画番号。薄い線は筆跡。", ink, label)
    if mismatches is not None:
        draw.text((20, 88), f"黒い輪は正解と違う画（{len(wrong)}画）。添え字は正解の種類。", ink, label)
    for i, (kind, stat) in enumerate(report["stats"].items()):
        x = 660 + 240 * i
        draw.ellipse((x, 42, x + 25, 67), fill=colors[kind])
        draw.text((x + 36, 39), f"{KIND_LABELS.get(kind, '保留')}  {stat['count']}画", ink, label)

    for i, (ch, rows) in enumerate(groups.items()):
        y, x = divmod(i, cols)
        x, y = x * cell, head + y * cell
        draw.rounded_rectangle((x + 4, y + 4, x + 236, y + 236), 10, fill="white")
        draw.text((x + 14, y + 8), ch, ink, label)
        marks, lines = [], []
        for row in rows:
            n = row["stroke"]
            try:
                p = np.asarray(traces[ch, n], dtype=float)
            except (ValueError, TypeError, OverflowError):
                continue
            if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
                continue
            points = [(x + 35 + u * 170, y + 45 + v * 170) for u, v in p[:, :2].clip(-.04, 1.04)]
            draw.line(points, fill="#a2adba", width=6, joint="curve")
            lines.extend(points)
            marks.append((points[-1], n, colors[row["kind"]]))
        # 短いはねを隠さないよう、番号を筆跡と他の番号から離す。
        labels = []
        angles = np.arange(16) * np.pi / 8
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        for (u, v), n, color in marks:
            candidates = np.vstack([directions * r for r in (24, 36, 50)]) + (u, v)
            a, b = candidates.T
            candidates = candidates[(a >= x+18) & (a <= x+222) & (b >= y+20) & (b <= y+222)
                                    & ((a > x+50) | (b > y+50))]
            clearance = np.linalg.norm(candidates[:, None] - lines, axis=2).min(axis=1) - 17
            if labels:
                dist = np.linalg.norm(candidates[:, None] - labels, axis=2).min(axis=1)
                clearance = np.minimum(clearance, dist - 27)
            score = np.minimum(clearance, 4) - 0.1 * np.linalg.norm(candidates - (u, v), axis=1)
            a, b = candidates[score.argmax()]
            labels.append((a, b))
            draw.line((u, v, a, b), fill=color, width=2)
            draw.ellipse((u - 4, v - 4, u + 4, v + 4), fill=color)
            draw.ellipse((a - 12, b - 12, a + 12, b + 12), fill=color)
            draw.text((a, b), str(n), "white", number, anchor="mm")
            if (ch, n) in wrong:
                draw.ellipse((a - 15, b - 15, a + 15, b + 15), outline="black", width=3)
                draw.text((a + 16, b - 2), KIND_LABELS[wrong[ch, n]], "black", number, anchor="lm")
    return np.asarray(sheet)[:, :, ::-1].copy()
