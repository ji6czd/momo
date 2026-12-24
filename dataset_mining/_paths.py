"""各スクリプトが共有するパスとモデルの定義。

    from _paths import *

- ROOT     リポジトリの根（このファイルの1つ上のフォルダ）
- DATASET  `dataset/`。最終成果の `mining_*.tsv` はここに書く
- LEX_DIR  Sudachi の `small_lex.csv` / `core_lex.csv` を置く場所（このディレクトリ）
- SP       中間ファイルの置き場（このディレクトリ直下の `work/`）

予測器は `predictor()` で作る。既定は wheel に同梱のモデル（窓7）。別のモデルで
試すときは環境変数 `MOMO_MODEL_FILE` に .mbm のパスを入れる。
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATASET = os.path.join(ROOT, "dataset")
LEX_DIR = SCRIPT_DIR
SP = os.path.join(SCRIPT_DIR, "work")
os.makedirs(SP, exist_ok=True)


def predictor():
    """momors_py の予測器。`.kana` から空白を除けば momo.exe の1行出力と同じ。"""
    import momors_py

    model_file = os.environ.get("MOMO_MODEL_FILE")
    if model_file:
        return momors_py.Predictor(model_file)
    return momors_py.Predictor.from_bundled("large")


__all__ = ["SCRIPT_DIR", "ROOT", "DATASET", "LEX_DIR", "SP", "predictor"]
