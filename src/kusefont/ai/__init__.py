"""AI（ニューラルネット）を使う機能。すべて任意で、無くても静的解析だけで動く。

方針:
- 推論は ONNX Runtime で行う（Windows では DirectML で GPU を使える）
- モデルは %LOCALAPPDATA%\\KuseFont\\models に置く（インストーラーには同梱しない）
- AI の出力は必ず静的な特徴量でチェックしてから使う
"""
