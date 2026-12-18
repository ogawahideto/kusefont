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
from .fonts import FontFace, discover_fonts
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
        glyphs, warnings = scan.scan_many(paths, template_chars)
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

    def suggest_bases(self, font_dirs: list[str | Path], top_k: int = 5) -> list[matching.MatchResult]:
        return matching.rank_fonts(self.glyphs, discover_fonts(font_dirs), top_k)

    def analyze(self) -> StyleEstimate:
        if self.base is None:
            raise ValueError("ベースフォントが選ばれていません。")
        if not self.glyphs:
            raise ValueError("字形がありません。先にスキャン画像を取り込んでください。")
        sb = {c: v for c, v in self.sidebearings.items() if c in self.glyphs}
        self.estimate = estimate_style(self.glyphs, self.base, sb or None)
        return self.estimate

    def build(self, out_path: str | Path, progress=None) -> Path:
        if self.base is None or self.estimate is None:
            raise ValueError("先に解析を実行してください。")
        return build_font(self.base, self.estimate, out_path, self.family_name, self.charset,
                          self.strength, self.per_char_blend, progress, self.letter_spacing)
