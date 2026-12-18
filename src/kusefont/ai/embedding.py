"""字形の「雰囲気の近さ」を測るための埋め込み。

ONNX モデル（models/glyph_embed.onnx）があればそれを使い、
なければ HOG 特徴量（静的な手法）にフォールバックする。
呼び出し側はどちらが使われているかを気にしなくてよい。

ONNX モデルの入出力仕様（自作・差し替え時はこれに合わせる）:
    入力  "image": float32 [N, 1, 64, 64]、0..1、インク = 1
    出力  "embedding": float32 [N, D]（L2 正規化は呼び出し側で行う）
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from skimage.feature import hog

from ..features import normalize_shape
from ..io_utils import app_data_dir

MODEL_NAME = "glyph_embed.onnx"


def model_path() -> Path:
    return app_data_dir() / "models" / MODEL_NAME


@lru_cache(maxsize=1)
def _session():
    p = model_path()
    if not p.exists():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    providers = [x for x in ("DmlExecutionProvider", "CPUExecutionProvider")
                 if x in ort.get_available_providers()]
    return ort.InferenceSession(str(p), providers=providers)


def backend_name() -> str:
    return "onnx" if _session() is not None else "hog"


def embed(binary_images: list[np.ndarray]) -> np.ndarray:
    """二値画像のリストを L2 正規化済みベクトル [N, D] にする。"""
    shapes = np.stack([normalize_shape(b, 64) for b in binary_images])
    sess = _session()
    if sess is not None:
        out = sess.run(["embedding"], {"image": shapes[:, None].astype(np.float32)})[0]
    else:
        out = np.stack([hog(s, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
                        for s in shapes])
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
    return out.astype(np.float32)
