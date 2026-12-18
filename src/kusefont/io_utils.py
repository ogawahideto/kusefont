"""Windows で安全に動く I/O ヘルパー。

cv2.imread / cv2.imwrite は Windows で日本語を含むパスを開けないため、
画像の読み書きは必ずここを経由する。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def imread(path: str | os.PathLike, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"画像を読み込めませんでした: {path}")
    return img


def imwrite(path: str | os.PathLike, img: np.ndarray) -> None:
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise ValueError(f"画像を書き出せませんでした: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def write_json(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def app_data_dir() -> Path:
    """ユーザーごとのデータ置き場（Windows: %LOCALAPPDATA%\\KuseFont）。"""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    d = base / "KuseFont"
    d.mkdir(parents=True, exist_ok=True)
    return d
