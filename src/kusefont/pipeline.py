"""GUI と CLI から共通で使う処理の流れと、プロジェクトフォルダの読み書き。

プロジェクトフォルダの構成:
    project.json        設定（ベースフォント・強さ・フォント名など）と推定結果
    glyphs/U+3042.png   スキャンから切り出した字形（インク=白）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, matching, scan
from .builder import build_font
from .fonts import FontFace, discover_fonts, suits_japanese
from .io_utils import imread, imwrite, read_json, write_json
from .style import StyleEstimate, estimate_style


@dataclass
class Project:
    root: Path
    glyphs: dict[str, np.ndarray] = field(default_factory=dict)
    base: FontFace | None = None
    estimate: StyleEstimate | None = None
    family_name: str = "MyHand"
    strength: float = 1.0
    per_char_blend: float = 0.5
    charset: str = "basic"
    letter_spacing: float = 0.0  # ユーザー指定の字間（em 比）。全グリフに足す
    # 手本がフォントのときだけ記録する「文字 → 左右の余白の合計（em 比）」。英数字の字間推定に使う
    sidebearings: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    # --- 保存・読み込み -----------------------------------------------------
    def save(self) -> None:
        gdir = self.root / "glyphs"
        gdir.mkdir(parents=True, exist_ok=True)
        for ch, img in self.glyphs.items():
            imwrite(gdir / f"U+{ord(ch):04X}.png", img)
        write_json(self.root / "project.json", {
            "version": 1,
            "base": self.base.to_dict() if self.base else None,
            "estimate": self.estimate.to_dict() if self.estimate else None,
            "family_name": self.family_name,
            "strength": self.strength,
            "per_char_blend": self.per_char_blend,
            "charset": self.charset,
            "letter_spacing": self.letter_spacing,
            "sidebearings": self.sidebearings,
        })

    @staticmethod
    def load(root: str | Path) -> "Project":
        root = Path(root)
        d = read_json(root / "project.json")
        p = Project(root)
        p.base = FontFace(**d["base"]) if d.get("base") else None
        p.estimate = StyleEstimate.from_dict(d["estimate"]) if d.get("estimate") else None
        p.family_name = d.get("family_name", p.family_name)
        p.strength = d.get("strength", p.strength)
        p.per_char_blend = d.get("per_char_blend", p.per_char_blend)
        p.charset = d.get("charset", p.charset)
        p.letter_spacing = d.get("letter_spacing", 0.0)
        p.sidebearings = d.get("sidebearings", {})
        for f in sorted((root / "glyphs").glob("U+*.png")):
            ch = chr(int(f.stem[2:], 16))
            img = imread(f, 0)
            p.glyphs[ch] = np.where(img > 127, 255, 0).astype(np.uint8)
        return p

    # --- 処理 ------------------------------------------------------------------
    def import_scans(self, paths: list[str | Path], template_chars: str = config.TEMPLATE_CHARS) -> int:
        """スキャン画像（紙）と、スマホ記入ページの JSON をまとめて取り込む。"""
        paths = [Path(p) for p in paths]
        jsons = [p for p in paths if p.suffix.lower() == ".json"]
        images = [p for p in paths if p.suffix.lower() != ".json"]
        glyphs, warnings = scan.scan_many(images, template_chars) if images else ({}, [])
        for p in jsons:
            try:
                g, w = scan.load_phone_json(p)
            except (scan.ScanError, ValueError, OSError) as e:
                warnings.append(f"{p.name}: {e}")
                continue
            glyphs.update(g)
            warnings += [f"{p.name}: {x}" for x in w]
        self.glyphs.update(glyphs)
        self.warnings = warnings
        return len(glyphs)

    def import_font(self, face: FontFace, chars: str = config.TEMPLATE_CHARS) -> int:
        """手書き風フォントを「手本」として取り込む（スキャンの代わり）。

        記入枠と同じ座標系で描画するので、以降の解析はスキャンと同じ流れで使える。
        測るのは傾きや太さなどの数値だけで、手本フォントのアウトライン自体は出力に入らない。
        """
        from .fonts import glyph_metrics, has_glyph, render_glyph

        n = 0
        for ch in chars:
            if has_glyph(face, ch):
                self.glyphs[ch] = render_glyph(face, ch, config.GLYPH_PX)
                adv, ink_w = glyph_metrics(face, ch)
                self.sidebearings[ch] = adv - ink_w
                n += 1
        self.warnings = []
        return n

    def suggest_bases(self, font_dirs: list[str | Path], quick: bool = False,
                      progress=None) -> list[matching.MatchResult]:
        """フォントフォルダの OFL フォントから、書き手に合うベースを近い順に返す。

        quick=False（既定）なら全候補に実際に癖を適用して比べる（候補 1 個あたり 4 秒ほど。get_fonts.ps1 の 36 個で 2〜3 分）。
        quick=True なら静的特徴だけで並べる（数秒。精度は落ちる）。
        """
        candidates = [f for f in discover_fonts(font_dirs) if suits_japanese(f)]
        if quick:
            return matching.rank_fonts(self.glyphs, candidates, top_k=len(candidates))
        sb = {c: v for c, v in self.sidebearings.items() if c in self.glyphs} or None
        return matching.choose_base(self.glyphs, candidates, sb, progress=progress)

    def analyze(self) -> StyleEstimate:
        if self.base is None:
            raise ValueError("ベースフォントが選ばれていません。")
        if not self.glyphs:
            raise ValueError("字形がありません。先にスキャン画像を取り込んでください。")
        sb = {c: v for c, v in self.sidebearings.items() if c in self.glyphs}
        self.estimate = estimate_style(self.glyphs, self.base, sb or None)
        from .warp import mean_fields
        self.estimate.shape_fields = mean_fields(self.glyphs, self.base)
        from .parts import part_fields
        self.estimate.part_fields = part_fields(self.glyphs, self.base)
        from .boxes import measure as box_tapers
        self.estimate.box_tapers = box_tapers(self.glyphs, self.base)
        return self.estimate

    def direction_profile(self):
        from .directions import profile

        if self.base is None or self.estimate is None:
            raise ValueError("先に解析を実行してください。")
        return profile(self.glyphs, self.base, self.estimate, self.per_char_blend)

    def build(self, out_path: str | Path, progress=None, *, phone_endings=None,
              directions=None, direction_width=False, weight=None, style_name="Regular",
              weight_class=400, warp_strength=0.0, shape_strength=0.0,
              part_strength=0.0, warp_fields=None) -> Path:
        if self.base is None or self.estimate is None:
            raise ValueError("先に解析を実行してください。")
        from . import transform

        out = build_font(self.base, self.estimate, out_path, self.family_name, self.charset,
                         self.strength, self.per_char_blend, progress, self.letter_spacing,
                         phone_endings=phone_endings, directions=directions, direction_width=direction_width,
                         weight=weight, style_name=style_name, weight_class=weight_class,
                         warp_glyphs=self.glyphs if warp_strength > 0 else None, warp_strength=warp_strength,
                         shape_strength=shape_strength, part_strength=part_strength,
                         warp_fields=warp_fields)
        n_fail = len(transform.OFFSET_FAILURES)
        self.warnings = [f"{n_fail} 箇所で輪郭の加工に失敗し、元の形のまま残しました"] if n_fail else []
        return out
