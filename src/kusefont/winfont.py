"""Windows のユーザー単位フォントインストール（管理者権限不要）。"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def can_install() -> bool:
    return sys.platform == "win32"


def install_user_font(ttf_path: str | Path, display_name: str) -> Path:
    """%LOCALAPPDATA%\\Microsoft\\Windows\\Fonts にコピーし、HKCU に登録する。"""
    if sys.platform != "win32":
        raise OSError("フォントのインストールは Windows のみ対応しています。")
    import ctypes
    import os
    import winreg

    src = Path(ttf_path)
    dst_dir = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "Windows" / "Fonts"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    shutil.copy2(src, dst)

    key = r"Software\Microsoft\Windows NT\CurrentVersion\Fonts"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, f"{display_name} (TrueType)", 0, winreg.REG_SZ, str(dst))

    gdi32 = ctypes.windll.gdi32
    gdi32.AddFontResourceW(str(dst))
    HWND_BROADCAST, WM_FONTCHANGE = 0xFFFF, 0x001D
    ctypes.windll.user32.SendMessageTimeoutW(HWND_BROADCAST, WM_FONTCHANGE, 0, 0, 0x0002, 1000, None)
    return dst
