"""スマホ用の記入ページ（web/phone.html）を config.TEMPLATE_CHARS から生成する。

文字セットを変えたら実行し直す:  python scripts/make_phone_page.py
"""
from pathlib import Path

from kusefont import config

root = Path(__file__).resolve().parent.parent
src = (root / "web" / "phone_template.html").read_text(encoding="utf-8")
assert "__CHARS__" in src
out = src.replace("__CHARS__", config.TEMPLATE_CHARS)
(root / "web" / "phone.html").write_text(out, encoding="utf-8", newline="\n")
print(f"web/phone.html を生成しました（{len(config.TEMPLATE_CHARS)} 字）")
