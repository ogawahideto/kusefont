"""記入帳 JSON を選んで自分のフォントを作る。ダブルクリック時はファイル選択を表示する。"""
import sys
from datetime import datetime
from pathlib import Path

from kusefont.handwriting import create


def main():
    root = Path(__file__).resolve().parents[1]
    if len(sys.argv) == 1:
        from PySide6.QtWidgets import QApplication, QFileDialog
        app = QApplication([])
        filename, _ = QFileDialog.getOpenFileName(None, "記入帳で保存したファイルを選択",
                                                  str(Path.home() / "Downloads"), "JSON (*.json)")
        if not filename:
            return
    else:
        filename = sys.argv[1]
    family = "MyPen" + datetime.now().strftime("%y%m%d%H%M%S")
    folder = root / "out" / family
    folder.mkdir(parents=True, exist_ok=False)
    out = create(Path(filename), folder, root / "fonts", family)
    print("完成しました。sample.png で仕上がりを確認してください。", out, sep="\n")
    if len(sys.argv) == 1:
        import os
        os.startfile(folder)


if __name__ == "__main__":
    main()
