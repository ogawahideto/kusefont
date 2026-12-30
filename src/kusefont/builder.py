"""変形したアウトラインから新しい TrueType フォントを組み立てる。"""

from __future__ import annotations

import time
from dataclasses import replace
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pathops
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

from . import config
from .fonts import FontFace, clear_output_caches, open_face
from .scripts import script_of
from .standard import align_parts
from .style import StyleEstimate, StyleParams
from .transform import GlyphFrame, affine_for, is_proportional, new_advance, place_proportional, transform_path

ProgressFn = Callable[[int, int], None]


def resolve_charset(spec: str) -> str:
    """'basic' / 'latin' / 'kana' / 'all' を '+' でつないだ指定、または任意の文字列。"""
    if spec == "all":
        return ""
    parts = spec.split("+")
    if all(p in config.CHARSETS for p in parts):
        return "".join(config.CHARSETS[p] for p in parts)
    return spec


def _check_family_name(base_family: str, new_family: str) -> None:
    # OFL の Reserved Font Name 対策：ベースのファミリー名を含む名前は使わない
    if base_family.lower() in new_family.lower() or not new_family.strip():
        raise ValueError(f"フォント名にベースフォント名（{base_family}）を含めないでください。")


GAP_KEEP = 0.5   # 太らせるとき、画の間のすき間（狭い方から 20% の所）の半分は白く残す
GAP_PX = 192


def _weight_cap(base, ch: str) -> float:
    """字 ch を片側に太らせてよい量の上限（em 比）。画の間のすき間の狭さから決める。
    背景の骨格（すき間の中心線）上で、画までの距離（すき間の半分の幅）を測り、狭い方から 20% の値を使う。"""
    import cv2
    from skimage.morphology import skeletonize
    from .fonts import render_glyph

    g = render_glyph(base, ch, GAP_PX) > 127
    if g.sum() < 10:
        return float("inf")
    ys, xs = np.nonzero(g)
    inside = np.zeros_like(g)
    inside[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    white = ~g
    dt = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 5)
    v = dt[skeletonize(white) & inside]
    if len(v) < 10:
        return float("inf")
    return GAP_KEEP * float(np.percentile(v, 20)) / GAP_PX


def build_font(
    base: FontFace,
    estimate: StyleEstimate,
    out_path: str | Path,
    family_name: str,
    charset: str = "basic",
    strength: float = 1.0,
    per_char_blend: float = 0.5,
    progress: ProgressFn | None = None,
    letter_spacing: float = 0.0,
    phone_endings=None,
    directions=None,
    direction_width: bool = False,
    weight: float | None = None,
    style_name: str = "Regular",
    weight_class: int = 400,
    warp_glyphs: dict | None = None,
    warp_strength: float = 0.0,
    shape_strength: float = 0.0,
    part_strength: float = 0.0,
    warp_fields: dict | None = None,
) -> Path:
    """weight を渡すと、書き手の線の太さの代わりに全グリフをその量（em 比、片側）だけ太らせる。
    太さは筆記具で決まり癖ではないので、太さ違いのセットを作るときに使う。
    style_name が Regular 以外なら、ファミリー名に太さを付けた別ファミリーにし、
    typographic family（name ID 16/17）でひとまとめにする。
    warp_fields（字 → 変位場。前の太さで作ったときの _warp.FIELDS）を渡すと、手書きに寄せる変形を
    計算し直さず、その字にだけ同じ変位場を使う。太さ違いのセットで、線の太さによって変形の採否や
    動かし方が変わり、同じ字が太さごとに違う形になるのを防ぐ。"""
    src = open_face(base)
    _check_family_name(base.family, family_name)

    upm = src["head"].unitsPerEm
    os2 = src["OS/2"]
    hhea = src["hhea"]
    center_y = (os2.sTypoAscender + os2.sTypoDescender) / 2
    cmap = src.getBestCmap()
    hmtx = src["hmtx"]
    glyphset = src.getGlyphSet()

    # 角を丸める半径の上限：太さ調整後の線の半幅の 45%（それ以上は細い線が消える）
    sw = estimate.base_stroke_width or 0.08
    wd = weight if weight is not None else estimate.global_params.weight_delta * strength
    max_round = max(0.0, 0.45 * (sw / 2 + wd))

    from . import transform as _transform
    _transform.OFFSET_FAILURES.clear()
    _transform.ROUND_SKIPPED.clear()
    from . import warp as _warp
    _warp.APPLIED.clear()
    _warp.FIELDS.clear()
    from . import parts as _parts
    _parts.APPLIED.clear()
    part_lib = []
    if part_strength > 0 and estimate.part_fields:
        part_lib = _parts.library(sorted({k.split("|")[0] for k in estimate.part_fields}), base)
    if phone_endings is not None:
        phone_endings.applied.clear()

    # 全角字の大きさをベースに揃える倍率（StyleEstimate.size_reference）。癖の強さに合わせて弱める
    size_norm = 1 + (estimate.size_reference - 1) * strength

    chars = resolve_charset(charset)
    codepoints = sorted(cmap) if not chars else sorted({ord(c) for c in chars if ord(c) in cmap})
    names = [".notdef"] + sorted({cmap[cp] for cp in codepoints} - {".notdef"})

    rev = {}
    for cp in codepoints:
        rev.setdefault(cmap[cp], chr(cp))

    glyphs, metrics = {}, {}
    for i, name in enumerate(names):
        adv = hmtx[name][0] if name in hmtx.metrics else upm
        frame = GlyphFrame(upm, adv, center_y, letter_spacing if name != ".notdef" else 0.0, max_round)
        ch = rev.get(name)
        # 全体の癖 → 字種ごとの癖（大きさ・横幅・位置）→ 書いた字ならその字の癖を混ぜる
        params = estimate.params_for(ch).scaled(strength)
        if ch in estimate.per_char and per_char_blend > 0:
            # 字間は字種単位の値なので、文字ごとの癖と混ぜて薄めない
            mixed = params.blend(estimate.per_char[ch].scaled(strength), per_char_blend)
            params = replace(mixed, tracking=params.tracking)
        # フォント全体を size_norm で割る（字種間の大きさの比と、字面と字間の比は変わらない）
        params = replace(params, size_scale=params.size_scale / size_norm, tracking=params.tracking / size_norm)
        if weight is not None:
            # 画の込み入った字（轟・襲など）は、画の間のすき間が埋まらない範囲までしか太らせない
            wd_ch = min(weight, _weight_cap(base, ch)) if weight > 0 and ch else weight
            params = replace(params, weight_delta=wd_ch)

        path = pathops.Path()
        glyphset[name].draw(path.getPen(glyphSet=glyphset))
        if name == ".notdef":
            advance = adv
        elif len(path) > 0:
            if part_lib and ch and ch not in estimate.per_char and script_of(ch) == "kanji":
                # 書いていない漢字は、書いた漢字と同じ形の部品に、その部品のずれを当てる（変形前の輪郭に）
                matches = _parts.plan(ch, base, part_lib, estimate.part_fields)
                if matches:
                    from .config import GLYPH_PX
                    moved = _parts.apply_part_fields(path, frame, matches, part_strength, GLYPH_PX)
                    if moved is not path:
                        _parts.APPLIED[ch] = "".join(src for _, _, src in matches)
                    path = moved
            if estimate.box_tapers and ch and script_of(ch) == "kanji":
                # 四角（口・日など）を、書き手の台形の癖に合わせる（変形前の輪郭に）
                from . import boxes as _boxes
                path = _boxes.apply(path, estimate.box_tapers, upm, estimate.base_stroke_width or 0.06, strength)
            src_bounds = path.bounds
            path = transform_path(path, params, frame, name)
            if not is_proportional(frame):
                # 離れた画（ン・シ・ツ・ハなど）の向きを手本に合わせ、標準の書き方の範囲に収める
                path = align_parts(path, ch, estimate.stroke_parts.get(ch), strength)
            if warp_glyphs and warp_strength > 0 and ch in warp_glyphs:
                # 書いた字は、字の中の形（角・曲がり・画の配置）も手書きに寄せる
                if warp_fields is None:
                    flow = _warp.warp_flow(path, frame, warp_glyphs[ch], warp_strength)
                else:
                    flow = warp_fields.get(ch)
                warped = None if flow is None else _warp.apply_flow(path, frame, flow)
                if warped is None:
                    warped = path
                elif warp_fields is None:
                    _warp.FIELDS[ch] = flow
                if warped is not path:
                    _warp.APPLIED.append(ch)
                path = warped
            elif shape_strength > 0 and ch and (ch not in estimate.per_char):
                # 書いていない字には、書いた字に共通する配置の癖（字種ごとの平均変位場）を当てる
                fld = estimate.shape_fields.get(script_of(ch))
                if fld:
                    path = _warp.apply_mean_field(path, fld, shape_strength)
            apply_ends = phone_endings is not None and ch in phone_endings.targets
            if apply_ends or directions is not None:
                # 字全体の中心や丸め処理に終筆の変更を波及させない。
                x0, y0, x1, y1 = src_bounds
                affine = affine_for(params, frame, ((x0+x1)/2, (y0+y1)/2))
            if directions is not None and strength > 0 and not is_proportional(frame):
                from .directions import adjust
                from .fonts import render_glyph
                path = adjust(path, render_glyph(base, ch), frame, affine, directions, strength, direction_width)
            if apply_ends:
                path = phone_endings.apply(ch, path, base, frame, estimate.size_reference, strength, affine)
            if is_proportional(frame):
                # 英数字は変形後の実際の字面に合わせて左右の余白を置き直す
                path, advance = place_proportional(
                    path, src_bounds, params, frame,
                    target_sb=estimate.char_sidebearings.get(ch),
                    target_weight=strength * per_char_blend)
            else:
                advance = new_advance(params, frame)
        else:
            advance = new_advance(params, frame)  # スペースなど字面の無い字

        ttpen = TTGlyphPen(None)
        path.draw(Cu2QuPen(ttpen, max_err=1.0, reverse_direction=False))
        glyphs[name] = ttpen.glyph()
        metrics[name] = advance
        if progress and (i % 50 == 0 or i == len(names) - 1):
            progress(i + 1, len(names))

    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(names)
    fb.setupCharacterMap({cp: cmap[cp] for cp in codepoints})
    fb.setupGlyf(glyphs)
    glyf = fb.font["glyf"]
    fb.setupHorizontalMetrics({n: (metrics[n], getattr(glyf[n], "xMin", 0)) for n in names})
    fb.setupHorizontalHeader(ascent=hhea.ascent, descent=hhea.descent)

    base_name = src["name"]
    license_text = base_name.getDebugName(13) or ""
    license_url = base_name.getDebugName(14) or ""
    ps_name = "".join(ch for ch in family_name if ch.isascii() and ch.isalnum()) or "KuseFont"
    style_ps = "".join(ch for ch in style_name if ch.isascii() and ch.isalnum()) or "Regular"
    legacy_family = family_name if style_name == "Regular" else f"{family_name} {style_name}"
    names = {
        "familyName": legacy_family,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{ps_name}-{style_ps};{int(time.time())}",
        "fullName": f"{family_name} {style_name}",
        "psName": f"{ps_name}-{style_ps}",
        "version": "Version 1.000",
        "copyright": (base_name.getDebugName(0) or "") + f" Modified with KuseFont from {base.family}.",
        "licenseDescription": license_text,
        "licenseInfoURL": license_url,
        "description": f"Derived from {base.family} by applying handwriting style parameters.",
    }
    if style_name != "Regular":
        names.update(typographicFamily=family_name, typographicSubfamily=style_name)
    fb.setupNameTable(names)
    fb.setupOS2(
        sTypoAscender=os2.sTypoAscender, sTypoDescender=os2.sTypoDescender,
        sTypoLineGap=os2.sTypoLineGap, usWinAscent=os2.usWinAscent, usWinDescent=os2.usWinDescent,
        achVendID="NONE", usWeightClass=weight_class, fsType=0,
        ulUnicodeRange1=os2.ulUnicodeRange1, ulUnicodeRange2=os2.ulUnicodeRange2,
        ulUnicodeRange3=os2.ulUnicodeRange3, ulUnicodeRange4=os2.ulUnicodeRange4,
        ulCodePageRange1=getattr(os2, "ulCodePageRange1", 1),
        ulCodePageRange2=getattr(os2, "ulCodePageRange2", 0),
    )
    fb.setupPost()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    replacing = out_path.exists()
    fb.save(str(out_path))
    if replacing:
        clear_output_caches()
    return out_path
