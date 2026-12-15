"""組み立て済みのアドオン（nvda/build/addon）の engine と momors_py を、そのまま試す。

先に `task nvda` でアドオンを組み立てておくこと。
"""

import sys
from pathlib import Path

import pytest

PLUGIN_DIR = (
    Path(__file__).resolve().parents[1]
    / "build"
    / "addon"
    / "globalPlugins"
    / "momoBraille"
)
LIB_DIR = PLUGIN_DIR / "_lib"

if not (LIB_DIR / "momors_py" / "momors_py.pyd").is_file():
    pytest.exit(
        f"{LIB_DIR} に momors_py がない。先に `task nvda` でアドオンを組み立てること",
        returncode=2,
    )

# engine.py は NVDA に依存しないので、プラグインのディレクトリから直接読み込める。
sys.path[:0] = [str(LIB_DIR), str(PLUGIN_DIR)]
