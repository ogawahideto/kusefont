"""変形したアウトラインから新しい TrueType フォントを組み立てる。"""

from __future__ import annotations

import time
from dataclasses import replace
from collections.abc import Callable
from pathlib import Path

import pathops
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

from . import config
from .fonts import FontFace, clear_output_caches, open_face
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
) -> Path:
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
    max_round = max(0.0, 0.45 * (sw / 2 + estimate.global_params.weight_delta * strength))

    from . import transform as _transform
    _transform.OFFSET_FAILURES.clear()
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

        path = pathops.Path()
        glyphset[name].draw(path.getPen(glyphSet=glyphset))
        if name == ".notdef":
            advance = adv
        elif len(path) > 0:
            src_bounds = path.bounds
            path = transform_path(path, params, frame, name)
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
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{ps_name}-Regular;{int(time.time())}",
        "fullName": f"{family_name} Regular",
        "psName": f"{ps_name}-Regular",
        "version": "Version 1.000",
        "copyright": (base_name.getDebugName(0) or "") + f" Modified with KuseFont from {base.family}.",
        "licenseDescription": license_text,
        "licenseInfoURL": license_url,
        "description": f"Derived from {base.family} by applying handwriting style parameters.",
    })
    fb.setupOS2(
        sTypoAscender=os2.sTypoAscender, sTypoDescender=os2.sTypoDescender,
        sTypoLineGap=os2.sTypoLineGap, usWinAscent=os2.usWinAscent, usWinDescent=os2.usWinDescent,
        achVendID="NONE", usWeightClass=400, fsType=0,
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
