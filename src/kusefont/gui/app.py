"""PySide6 製の GUI。重い処理はすべて Worker（別スレッド）で実行する。

画面構成（タブ）:
    1. 記入シート   テンプレート PDF の書き出し
    2. 取り込み     スキャン画像の読み込みと字形の確認
    3. ベース選び   近いオープンフォントの提案と解析
    4. 調整・書き出し  パラメータ調整、プレビュー、TTF 書き出し、インストール
"""

from __future__ import annotations

import sys
import threading
import tempfile
from dataclasses import fields
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QHeaderView, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSlider, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout,
    QWidget,
)

from .. import config, winfont
from ..fonts import FontFace, list_faces
from ..io_utils import app_data_dir
from ..pipeline import Project
from ..style import LIMITS, StyleEstimate, StyleParams
from ..template import generate_template

PARAM_LABELS = {
    "slant_deg": "傾き（度）",
    "rise_deg": "右上がり（度）",
    "weight_delta": "太さ（em 比）",
    "width_scale": "横幅",
    "size_scale": "大きさ",
    "offset_x": "位置ずれ 横",
    "offset_y": "位置ずれ 縦",
    "jitter": "揺らぎ",
    "tracking": "字間 英数字（em 比）",
    "round_out": "角の丸み 外側（em 比）",
    "round_in": "角の丸み 内側（em 比）",
}


def stroke_summary(est: StyleEstimate) -> str:
    """とめ・はね・はらいの統計を、書き手とベースフォントで並べた文章にする。"""
    u, b = est.stroke_stats.get("user", {}), est.stroke_stats.get("base", {})

    def f(d, k, fmt):
        v = d.get(k)
        return "-" if v is None else format(v, fmt)

    rows = [("はらいの先の細さ", "harai_taper", ".2f", "小さいほど細く抜く"),
            ("はねの角度", "hane_angle", ".0f", "度"),
            ("はねの長さ", "hane_len", ".3f", "em"),
            ("とめの膨らみ", "tome_bulge", ".2f", "1 より大きいと膨らむ")]
    lines = ["とめ・はね・はらい（あなた / ベース）"]
    for label, k, fmt, note in rows:
        lines.append(f"・{label}: {f(u, k, fmt)} / {f(b, k, fmt)}（{note}）")
    lines.append("※ 現在は検出と比較のみで、フォントへの反映は今後の対応です")
    return "\n".join(lines)


def default_font_dirs() -> list[Path]:
    dirs = [app_data_dir() / "fonts"]
    if getattr(sys, "frozen", False):
        dirs.insert(0, Path(sys.executable).parent / "fonts")
    else:
        dirs.insert(0, Path(__file__).resolve().parents[3] / "fonts")
    return dirs


# --- バックグラウンド実行 -----------------------------------------------------
# 重い処理は Python 標準のスレッドで動かし、結果と進捗は Qt のシグナルで GUI スレッドに返す。
# QThread 上で OpenCV / Pillow(FreeType) / skimage を動かすと、ウィンドウ表示中に
# 実行のたびに違う場所でセグメンテーション違反が起きた（PySide6 6.12 + Python 3.13 で再現）。
# 同じ処理を threading.Thread で動かすと再現しないので、こちらに統一している。
WORKER_STACK_BYTES = 64 * 1024 * 1024  # Windows の既定（1MB）では足りない処理があるため


class Worker(QObject):
    """GUI スレッドに置くシグナルの中継役。emit は作業スレッドから呼ばれる（自動でキュー接続になる）。"""

    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(int, int)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self):
        try:
            self.finished.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:  # noqa: BLE001  GUI に表示するため全部拾う
            self.failed.emit(f"{type(e).__name__}: {e}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KuseFont — 手書きの癖からフォントを作る")
        self.resize(980, 720)
        self.project = Project(app_data_dir() / "projects" / "default")
        self._threads: list[Worker] = []  # 実行中の処理
        self._preview_count = 0

        tabs = QTabWidget()
        tabs.addTab(self._tab_template(), "1. 記入シート")
        tabs.addTab(self._tab_import(), "2. 取り込み")
        tabs.addTab(self._tab_base(), "3. ベース選び・解析")
        tabs.addTab(self._tab_adjust(), "4. 調整・書き出し")
        self.setCentralWidget(tabs)

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(240)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)

        if (self.project.root / "project.json").exists():
            self._load_project(self.project.root)

    # --- 共通 -------------------------------------------------------------------
    def run_bg(self, fn, *args, on_done=None, busy="処理中…", with_progress=False, **kwargs):
        """fn を別スレッドで実行する。with_progress=True なら fn に progress=(i, n) コールバックを渡す。"""
        worker = Worker(fn, *args, **kwargs)
        if with_progress:
            worker.kwargs["progress"] = worker.progress.emit

        def cleanup():
            self._threads.remove(worker)
            self.progress.hide()
            self.statusBar().clearMessage()

        def ok(result):
            cleanup()
            if on_done:
                on_done(result)

        def ng(msg):
            cleanup()
            QMessageBox.warning(self, "エラー", msg)

        worker.finished.connect(ok)
        worker.failed.connect(ng)
        worker.progress.connect(lambda i, n: (self.progress.setMaximum(n), self.progress.setValue(i)))
        self._threads.append(worker)
        self.statusBar().showMessage(busy)
        self.progress.setRange(0, 0)
        self.progress.show()
        old = threading.stack_size()
        threading.stack_size(WORKER_STACK_BYTES)
        try:
            threading.Thread(target=worker.run, daemon=True, name="kusefont-worker").start()
        finally:
            threading.stack_size(old)
        return worker

    # --- 1. 記入シート ------------------------------------------------------------
    def _tab_template(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel(
            "記入シート（A4）を書き出して印刷し、各マスに文字を書いてください。\n"
            "・四隅の黒い四角（マーカー）が写るようにスキャンまたは撮影します\n"
            "・枠からはみ出さないように、普段どおりの字で書くのがコツです\n"
            f"・{len(config.TEMPLATE_CHARS)} 文字（ひらがな・漢字の一部・英数字）"))
        b = QPushButton("記入シートを書き出す…")
        b.clicked.connect(self._export_template)
        v.addWidget(b)
        v.addStretch()
        return w

    def _export_template(self):
        d = QFileDialog.getExistingDirectory(self, "書き出し先フォルダ")
        if not d:
            return
        self.run_bg(generate_template, d, busy="記入シートを生成中…",
                    on_done=lambda paths: QDesktopServices.openUrl(QUrl.fromLocalFile(d)))

    # --- 2. 取り込み --------------------------------------------------------------
    def _tab_import(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.project_label = QLabel()
        row.addWidget(self.project_label, 1)
        for text, slot in [("プロジェクトを開く…", self._open_project),
                           ("新規プロジェクト…", self._new_project),
                           ("スキャン画像を追加…", self._add_scans),
                           ("フォントを手本にする…", self._import_font)]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addLayout(row)
        self.show_strokes = QCheckBox("とめ・はね・はらいを表示（青=とめ 赤=はね 緑=はらい 灰=書き始め 黄=鋭い角）")
        self.show_strokes.toggled.connect(lambda _: self._refresh_glyphs())
        v.addWidget(self.show_strokes)
        self.glyph_list = QListWidget()
        self.glyph_list.setViewMode(QListWidget.IconMode)
        self.glyph_list.setIconSize(QSize(56, 56))
        self.glyph_list.setResizeMode(QListWidget.Adjust)
        self.glyph_list.setSpacing(4)
        v.addWidget(self.glyph_list, 1)
        self.import_msg = QLabel()
        self.import_msg.setWordWrap(True)
        v.addWidget(self.import_msg)
        self._refresh_project_label()
        return w

    def _refresh_project_label(self):
        self.project_label.setText(f"プロジェクト: {self.project.root}　（{len(self.project.glyphs)} 文字）")

    def _refresh_glyphs(self):
        self.glyph_list.clear()
        overlay = self.show_strokes.isChecked() if hasattr(self, "show_strokes") else False
        self.glyph_list.setIconSize(QSize(112, 112) if overlay else QSize(56, 56))
        if overlay:
            from ..strokes import overlay as stroke_overlay
        for ch, img in sorted(self.project.glyphs.items()):
            if overlay:
                rgb = np.ascontiguousarray(stroke_overlay(img)[:, :, ::-1])
                qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888).copy()
            else:
                inv = 255 - img
                qimg = QImage(inv.data, inv.shape[1], inv.shape[0], inv.strides[0], QImage.Format_Grayscale8).copy()
            self.glyph_list.addItem(QListWidgetItem(QIcon(QPixmap.fromImage(qimg)), ch))
        self._refresh_project_label()

    def _open_project(self):
        d = QFileDialog.getExistingDirectory(self, "プロジェクトフォルダ")
        if d:
            self._load_project(Path(d))

    def _new_project(self):
        d = QFileDialog.getExistingDirectory(self, "新しいプロジェクトを作るフォルダ（空のフォルダ）")
        if d:
            self.project = Project(Path(d))
            self._clear_endings()
            self.project.save()
            self._refresh_glyphs()
            self._refresh_base()
            self._load_params()

    def _load_project(self, root: Path):
        try:
            self.project = Project.load(root)
            self._clear_endings()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "エラー", f"開けませんでした: {e}")
            return
        self._refresh_glyphs()
        self._refresh_base()
        self._load_params()

    def _add_scans(self):
        files, _ = QFileDialog.getOpenFileNames(self, "スキャン画像・スマホの書き出し", "", "スキャン画像／スマホの書き出し (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.json)")
        if not files:
            return

        def done(n):
            if n:
                self._clear_endings()
                if len(files) == 1 and Path(files[0]).suffix.lower() == ".json":
                    self._select_endings(files[0])
            self.project.save()
            self._refresh_glyphs()
            msg = f"{n} 文字を取り込みました。"
            if self.project.warnings:
                msg += "\n" + "\n".join(self.project.warnings)
            self.import_msg.setText(msg)

        self.run_bg(self.project.import_scans, files, busy="スキャンを解析中…", on_done=done)

    def _import_font(self):
        f, _ = QFileDialog.getOpenFileName(self, "手本にする手書き風フォント", "", "フォント (*.ttf *.otf *.ttc *.otc)")
        if not f:
            return
        faces = list_faces(f)
        if not faces:
            QMessageBox.warning(self, "エラー", "フォントを開けませんでした。")
            return

        def done(n):
            if n:
                self._clear_endings()
            self.project.save()
            self._refresh_glyphs()
            self.import_msg.setText(f"{faces[0].label} から {n} 文字を手本として取り込みました。")

        self.run_bg(self.project.import_font, faces[0], busy="フォントを取り込み中…", on_done=done)

    # --- 3. ベース選び・解析 ------------------------------------------------------
    def _tab_base(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.font_dir = QLineEdit(str(default_font_dirs()[0]))
        row.addWidget(QLabel("フォントフォルダ:"))
        row.addWidget(self.font_dir, 1)
        b = QPushButton("参照…")
        b.clicked.connect(lambda: (d := QFileDialog.getExistingDirectory(self, "フォントフォルダ")) and self.font_dir.setText(d))
        row.addWidget(b)
        v.addLayout(row)
        v.addWidget(QLabel("フォルダ内の OFL などオープンライセンスのフォントすべてに、あなたの癖を実際に適用して比べ、\n"
                           "変形後にあなたの字に一番近くなるものを選びます（scripts\\get_fonts.ps1 で候補一式を取得できます）。"))

        row = QHBoxLayout()
        b = QPushButton("近いフォントを探す")
        b.clicked.connect(self._suggest)
        row.addWidget(b)
        b = QPushButton("フォントファイルを直接選ぶ…")
        b.clicked.connect(self._pick_font_file)
        row.addWidget(b)
        row.addStretch()
        v.addLayout(row)

        self.match_table = QTableWidget(0, 3)
        self.match_table.setHorizontalHeaderLabels(["近さ（小さいほど近い）", "フォント", "ファイル"])
        hh = self.match_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.match_table.setToolTip("各候補に実際に癖を適用して、あなたの字にどれだけ近づくかで並べています")
        self.match_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.match_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.match_table.itemSelectionChanged.connect(self._match_selected)
        v.addWidget(self.match_table, 1)

        row = QHBoxLayout()
        self.base_label = QLabel()
        row.addWidget(self.base_label, 1)
        b = QPushButton("このフォントで癖を解析")
        b.clicked.connect(self._analyze)
        row.addWidget(b)
        v.addLayout(row)
        self._matches: list = []
        self._refresh_base()
        return w

    def _refresh_base(self):
        b = self.project.base
        self.base_label.setText(f"ベースフォント: {b.label}" if b else "ベースフォント: 未選択")

    def _suggest(self):
        if not self.project.glyphs:
            QMessageBox.information(self, "KuseFont", "先にスキャン画像を取り込んでください。")
            return

        def done(results):
            self._matches = results
            self.match_table.setRowCount(len(results))
            for i, r in enumerate(results):
                score = r.synth_score if r.synth_score is not None else r.score
                for j, text in enumerate([f"{score:.3f}", r.face.label, Path(r.face.path).name]):
                    self.match_table.setItem(i, j, QTableWidgetItem(text))
            if not results:
                QMessageBox.information(self, "KuseFont", "候補が見つかりませんでした。フォントフォルダに OFL フォントを置いてください。")
                return
            self.match_table.selectRow(0)  # 一番近いものを選んでおく（変えたければ別の行を選ぶ）

        self.run_bg(self.project.suggest_bases, [self.font_dir.text()], on_done=done, with_progress=True,
                    busy="各候補に癖を適用して比べています（候補 1 個あたり 4 秒ほど。36 個で 2〜3 分）…")

    def _match_selected(self):
        rows = {i.row() for i in self.match_table.selectedItems()}
        if rows:
            self.project.base = self._matches[rows.pop()].face
            self._refresh_base()

    def _pick_font_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "フォントファイル", self.font_dir.text(), "フォント (*.ttf *.otf *.ttc *.otc)")
        if not f:
            return
        faces = list_faces(f)
        if not faces:
            QMessageBox.warning(self, "エラー", "フォントを開けませんでした。")
            return
        face: FontFace = faces[0]
        if not face.license_ok:
            r = QMessageBox.question(self, "ライセンス確認",
                                     f"{face.label} はオープンライセンスと判定できませんでした。\n"
                                     "改変・再配布が許可されているか確認しましたか？")
            if r != QMessageBox.Yes:
                return
        self.project.base = face
        self._refresh_base()

    def _analyze(self):
        def done(est: StyleEstimate):
            self.project.save()
            self._load_params()
            QMessageBox.information(self, "KuseFont", f"{len(est.used_chars)} 文字から癖を推定しました。「4. 調整・書き出し」で確認できます。"
                                    + ("\n\n" + stroke_summary(est) if est.stroke_stats else ""))

        self.run_bg(self.project.analyze, busy="癖を解析中…", on_done=done)

    # --- 4. 調整・書き出し --------------------------------------------------------
    def _tab_adjust(self) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)

        left = QFormLayout()
        self.param_boxes: dict[str, QDoubleSpinBox] = {}
        for f in fields(StyleParams):
            lo, hi = LIMITS[f.name]
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(3)
            box.setSingleStep((hi - lo) / 100)
            box.valueChanged.connect(self._params_edited)
            self.param_boxes[f.name] = box
            left.addRow(PARAM_LABELS[f.name], box)
        self.param_boxes["size_scale"].setToolTip(
            "1.0 = ベースフォントと同じ大きさ（全角字）。記入枠に対して小さく書いた分は自動で補正済み")

        self.strength = self._slider(0, 150, 100)
        left.addRow("癖の強さ（%）", self.strength)
        self.blend = self._slider(0, 100, 50)
        left.addRow("文字ごとの癖（%）", self.blend)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(-0.05, 0.3)
        self.spacing.setDecimals(3)
        self.spacing.setSingleStep(0.01)
        self.spacing.setToolTip("すべての字の送り幅に足す量。スキャンからは字間を測れないので、ここで好みに合わせる")
        left.addRow("字間を広げる（em 比）", self.spacing)
        self.charset = QComboBox()
        self.charset.addItems(["basic", "jis1", "latin", "kana", "latin+kana", "all"])
        self.charset.setToolTip("jis1 は基本セットに JIS 第1水準漢字・記号・全角英数字を追加します。")
        left.addRow("収録する文字", self.charset)
        self.family = QLineEdit(self.project.family_name)
        left.addRow("フォント名", self.family)
        h.addLayout(left)

        right = QVBoxLayout()
        self.preview_text = QPlainTextEdit("あいうえお かきくけこ 東京\nThe quick brown fox 0123")
        self.preview_text.setMaximumHeight(80)
        right.addWidget(self.preview_text)
        self.end_source = None
        options = QHBoxLayout()
        self.end_mode = QComboBox()
        self.end_mode.addItems(["終筆の調整なし", "はねのみ", "はね・とめ・はらい"])
        self.end_mode.setEnabled(False)
        self.end_mode.setToolTip("はねの長さと向き、とめ・はらいの向きを調整します。線幅は変えません。")
        choose = QPushButton("スマホの筆跡を選択…")
        choose.clicked.connect(self._choose_endings)
        self.end_label = QLabel("未選択")
        options.addWidget(QLabel("終筆（試験）"))
        options.addWidget(choose)
        options.addWidget(self.end_mode)
        options.addWidget(self.end_label, 1)
        right.addLayout(options)
        self.direction_mode = QComboBox()
        self.direction_mode.addItems(["向き別の補正なし", "角度のみ（スマホ向け）", "角度と線幅（紙向け）"])
        self.direction_mode.setToolTip("手本とベースで対応する直線を測り、未記入字を含む全角字に反映します。")
        direction_row = QHBoxLayout()
        direction_row.addWidget(QLabel("画の向き（試験）"))
        direction_row.addWidget(self.direction_mode)
        direction_row.addStretch()
        right.addLayout(direction_row)
        self.end_result = QLabel()
        self.end_result.setWordWrap(True)
        self.end_mode.currentIndexChanged.connect(lambda _: self.end_result.clear())
        self.direction_mode.currentIndexChanged.connect(lambda _: self.end_result.clear())
        right.addWidget(self.end_result)
        self.preview = QLabel("（プレビュー）")
        self.preview.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.preview.setWordWrap(True)
        self.preview.setStyleSheet("background: white; color: black; padding: 12px;")
        right.addWidget(self.preview, 1)
        row = QHBoxLayout()
        for text, slot in [("プレビュー", self._preview), ("TTF を書き出す…", self._export),
                           ("このPCにインストール", self._install)]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        b.setEnabled(winfont.can_install())  # 最後のボタン（インストール）は Windows のみ
        right.addLayout(row)
        h.addLayout(right, 1)
        return w

    def _slider(self, lo, hi, val) -> QSlider:
        s = QSlider(Qt.Horizontal)
        s.setRange(lo, hi)
        s.setValue(val)
        return s

    def _load_params(self):
        est = self.project.estimate
        p = est.global_params if est else StyleParams()
        for name, box in self.param_boxes.items():
            box.blockSignals(True)
            box.setValue(self._to_display(name, getattr(p, name)))
            box.blockSignals(False)
        self.strength.setValue(int(self.project.strength * 100))
        self.blend.setValue(int(self.project.per_char_blend * 100))
        self.spacing.setValue(self.project.letter_spacing)
        self.family.setText(self.project.family_name)
        i = self.charset.findText(self.project.charset)
        if i >= 0:
            self.charset.setCurrentIndex(i)

    def _params_edited(self):
        if self.project.estimate is None:
            self.project.estimate = StyleEstimate(StyleParams())
        # 字種別・文字別の値にも同じ変化を加える（全体値だけ変えても、それらがある字には効かないため）
        self.project.estimate.set_global(StyleParams(
            **{n: self._from_display(n, b.value()) for n, b in self.param_boxes.items()}))

    # 「大きさ」は全角字の大きさの基準（size_reference）で割った相対値で表示する。
    # 書き出し時に size_reference で割るので、1.0 がベースと同じ大きさになる
    def _size_ref(self) -> float:
        est = self.project.estimate
        return est.size_reference if est and est.size_reference > 0 else 1.0

    def _to_display(self, name: str, v: float) -> float:
        return v / self._size_ref() if name == "size_scale" else v

    def _from_display(self, name: str, v: float) -> float:
        return v * self._size_ref() if name == "size_scale" else v

    def _sync_settings(self):
        self.project.strength = self.strength.value() / 100
        self.project.per_char_blend = self.blend.value() / 100
        self.project.letter_spacing = self.spacing.value()
        self.project.charset = self.charset.currentText()
        self.project.family_name = self.family.text().strip() or "MyHand"

    def _clear_endings(self):
        self.direction_mode.setCurrentIndex(0)
        self.end_source = None
        self.end_mode.setCurrentIndex(0)
        self.end_mode.setEnabled(False)
        self.end_label.setText("未選択")
        self.end_label.setToolTip("")
        self.end_result.clear()

    def _select_endings(self, source):
        self.end_source = Path(source)
        name = self.end_source.name
        self.end_label.setText(name if len(name) <= 24 else name[:12] + "…" + name[-10:])
        self.end_label.setToolTip(str(self.end_source))
        self.end_mode.setEnabled(True)
        self.end_result.clear()

    def _choose_endings(self):
        source, _ = QFileDialog.getOpenFileName(self, "手本と同じスマホの書き出し", "", "JSON (*.json)")
        if source:
            self._select_endings(source)
            self.end_mode.setCurrentIndex(1)

    def _build_task(self):
        """画面の設定はメインスレッドで読み、筆跡の解析と書き出しは run_bg で行う。"""
        from ..hooks import PhoneEndings
        from dataclasses import replace

        mode, source = self.end_mode.currentIndex(), self.end_source
        direction_mode = self.direction_mode.currentIndex()
        proj = replace(self.project)
        self.end_result.clear()

        def build(out, progress=None):
            endings = None
            if mode and source:
                if Path(out).resolve() == source.resolve():
                    raise ValueError("スマホの筆跡と出力先は別のファイルにしてください。")
                endings = PhoneEndings.load(source, hooks_only=mode == 1)
            directions = proj.direction_profile() if direction_mode else None
            path = proj.build(out, progress, phone_endings=endings, directions=directions,
                              direction_width=direction_mode == 2)
            summary = [endings.summary()] if endings else []
            if directions:
                from ..directions import describe
                summary.append(describe(directions, direction_mode == 2))
            return path, "\n".join(summary), proj.warnings

        return proj, build

    def _show_build_result(self, result):
        path, summary, warnings = result
        self.project.warnings = warnings
        self.end_result.setText(summary)
        return path

    def _ready(self) -> bool:
        if self.project.base is None or self.project.estimate is None:
            QMessageBox.information(self, "KuseFont", "先に「3. ベース選び・解析」で解析を実行してください。")
            return False
        return True

    def _preview(self):
        if not self._ready():
            return
        self._sync_settings()
        text = self.preview_text.toPlainText()
        self._preview_count += 1
        name = f"KusePreview{self._preview_count}"
        out = Path(tempfile.gettempdir()) / f"{name}.ttf"
        proj, build = self._build_task()
        proj.family_name, proj.charset = name, "".join(sorted(set(text) - {"\n"}))

        def done(result):
            path = self._show_build_result(result)
            fid = QFontDatabase.addApplicationFont(str(path))
            fams = QFontDatabase.applicationFontFamilies(fid)
            if not fams:
                QMessageBox.warning(self, "エラー", "プレビュー用フォントを読み込めませんでした。")
                return
            self.preview.setFont(QFont(fams[0], 36))
            self.preview.setText(text)

        self.run_bg(build, out, busy="プレビューを生成中…", on_done=done)

    def _export(self):
        if not self._ready():
            return
        self._sync_settings()
        f, _ = QFileDialog.getSaveFileName(self, "書き出し先", f"{self.project.family_name}.ttf", "TrueType (*.ttf)")
        if not f:
            return
        _, build = self._build_task()
        def done(result):
            path = self._show_build_result(result)
            self.project.save()
            QMessageBox.information(self, "KuseFont", f"書き出しました:\n{path}")

        self.run_bg(build, f, busy="フォントを書き出し中…", on_done=done, with_progress=True)

    def _install(self):
        if not self._ready():
            return
        self._sync_settings()
        out = app_data_dir() / "output" / f"{self.project.family_name}.ttf"

        proj, build = self._build_task()
        def install():
            path, summary, warnings = build(out)
            return winfont.install_user_font(path, proj.family_name), summary, warnings

        def done(result):
            p = self._show_build_result(result)
            QMessageBox.information(self, "KuseFont", f"インストールしました（アプリの再起動が必要な場合があります）:\n{p}")

        self.run_bg(install, busy="インストール中…", on_done=done)

    def closeEvent(self, e):
        try:
            self._sync_settings()
            self.project.save()
        finally:
            super().closeEvent(e)


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("KuseFont")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
