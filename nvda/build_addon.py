"""NVDA アドオン momoBraille を組み立てて .nvda-addon にする。

使い方: uv run --no-project -p 3.13 python nvda/build_addon.py <momors_py の wheel か、それを置いたディレクトリ>

wheel は BERT なしで作ったもの（`uvx maturin build --release --no-default-features`）を渡す。
addon/ を build/addon/ に写し、wheel から momors_py（.pyd・__init__.py・同梱モデル）を
globalPlugins/momoBraille/_lib/ へ取り出し、manifest の版を momors-pyo3 の版にして、
dist/momoBraille-<版>.nvda-addon に固める。
"""

import argparse
import re
import shutil
import sys
import zipfile
from pathlib import Path

import tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADDON_SRC = HERE / "addon"
STAGE = HERE / "build" / "addon"
DIST = HERE / "dist"
PYPROJECT = ROOT / "momors" / "crates" / "momors-pyo3" / "pyproject.toml"
LIB_DIR = Path("globalPlugins") / "momoBraille" / "_lib"

# wheel から取り出すもの（.pyi・py.typed・dist-info は入れない）
WHEEL_MEMBER = re.compile(r"^momors_py/(__init__\.py|momors_py\.pyd|[^/]+\.mbm)$")
REQUIRED = {
    "momors_py/__init__.py",
    "momors_py/momors_py.pyd",
    "momors_py/basic_data_4.mbm",
    "momors_py/basic_data_7_compact.mbm",
    "momors_py/basic_data_7.mbm",
}


def find_wheel(path: Path) -> Path:
    if path.is_file():
        return path
    wheels = sorted(path.glob("momors_py-*-win_amd64.whl"))
    if len(wheels) != 1:
        sys.exit(
            f"{path} に momors_py の wheel がちょうど 1 つあるはず（{len(wheels)} 個）"
        )
    return wheels[0]


def read_version() -> str:
    with PYPROJECT.open("rb") as f:
        return tomllib.load(f)["project"]["version"]


def stage(wheel: Path, version: str) -> None:
    shutil.rmtree(STAGE, ignore_errors=True)
    shutil.copytree(
        ADDON_SRC, STAGE, ignore=shutil.ignore_patterns("__pycache__", "_lib")
    )

    manifest = STAGE / "manifest.ini"
    text, count = re.subn(
        r"(?m)^version = .*$",
        f"version = {version}",
        manifest.read_text(encoding="utf-8"),
    )
    if count != 1:
        sys.exit("manifest.ini の version 行が見つからない")
    manifest.write_text(text, encoding="utf-8", newline="\n")

    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if WHEEL_MEMBER.match(n)]
        if missing := REQUIRED - set(names):
            sys.exit(f"wheel に足りないもの: {sorted(missing)}")
        for name in names:
            target = STAGE / LIB_DIR / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))

    shutil.copyfile(ROOT / "LICENSE", STAGE / "LICENSE.txt")


def pack(version: str) -> Path:
    DIST.mkdir(exist_ok=True)
    out = DIST / f"momoBraille-{version}.nvda-addon"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(STAGE.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(STAGE).as_posix())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "wheel",
        type=Path,
        help="momors_py の wheel（BERT なし）か、それを置いたディレクトリ",
    )
    args = parser.parse_args()
    wheel = find_wheel(args.wheel)
    version = read_version()
    stage(wheel, version)
    out = pack(version)
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB, momors_py from {wheel.name})")


if __name__ == "__main__":
    main()
