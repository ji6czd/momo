"""長い 1 行を momo と NVDA の liblouis で点訳する時間を比べる（診断用）。

使い方: uv run --no-project -p 3.13 python -X utf8 nvda/bench_long_line.py [--nvda "C:/Program Files/NVDA"]

NVDA は読みの単位（行か段落）をまるごと点訳するので、折り返しのないエディットでは
何万字の行が来る。momo（組み立て済みアドオンの engine）と、NVDA に入っている liblouis の
漢点字・UEB 2級を同じ長さで測る。日本語は dataset/sample_sentences.tsv をつなげて使う。
先に `task nvda` でアドオンを組み立てておくこと。
"""

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "nvda" / "build" / "addon" / "globalPlugins" / "momoBraille"
sys.path[:0] = [str(PLUGIN_DIR / "_lib"), str(PLUGIN_DIR)]

import momors_py
from engine import MomoEngine

SIZES = (100, 1000, 8000, 65536, 262144)


def load_louis(nvda_dir: Path):
    os.add_dll_directory(str(nvda_dir))
    os.environ["LOUIS_TABLEPATH"] = str(nvda_dir / "louis" / "tables")
    lou = ctypes.CDLL(str(nvda_dir / "liblouis.dll"))
    if lou.lou_charSize() != 4:
        sys.exit("NVDA の liblouis は 32 ビット文字のはず")
    return lou


def louis_ms(lou, table: str, text: str) -> float:
    widechar = ctypes.c_uint32
    n = len(text)
    inbuf = (widechar * n)(*map(ord, text))
    inlen = ctypes.c_int(n)
    cap = n * 4 + 64
    outbuf = (widechar * cap)()
    outlen = ctypes.c_int(cap)
    start = time.perf_counter()
    ok = lou.lou_translateString(
        table.encode(),
        inbuf,
        ctypes.byref(inlen),
        outbuf,
        ctypes.byref(outlen),
        None,
        None,
        0,
    )
    elapsed = (time.perf_counter() - start) * 1000
    if not ok:
        sys.exit(f"liblouis が {table} で点訳できなかった")
    return elapsed


def japanese_text() -> str:
    lines = []
    for raw in (
        (ROOT / "dataset" / "sample_sentences.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
    ):
        text = raw.split("\t", 1)[0].strip()
        if text and any("\u4e00" <= c <= "\u9fff" for c in text):
            lines.append(text)
    return "".join(lines)


def repeat_to(text: str, n: int) -> str:
    return (text * (n // len(text) + 1))[:n]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvda", type=Path, default=Path(r"C:\Program Files\NVDA"))
    args = parser.parse_args()
    lou = load_louis(args.nvda)
    kantenji = "ja-kantenji.utb,braille-patterns.cti"
    ueb2 = "en-ueb-g2.ctb,braille-patterns.cti"
    louis_ms(lou, kantenji, "漢字")  # 表の読み込みを測らない
    louis_ms(lou, ueb2, "a")

    jp = japanese_text()
    en = (ROOT / "LICENSE").read_text(encoding="utf-8").replace("\n", " ")
    engines = {m: MomoEngine(momors_py, m, cacheSize=0) for m in ("large", "small")}

    print(
        f"{'字数':>8} | {'momo large':>10} | {'momo small':>10} | {'louis 漢点字':>12} | {'louis UEB2(英文)':>15}"
    )
    for n in SIZES:
        text = repeat_to(jp, n)
        times = []
        for engine in engines.values():
            start = time.perf_counter()
            engine.translate(text, 0)
            times.append((time.perf_counter() - start) * 1000)
        times.append(louis_ms(lou, kantenji, text))
        times.append(louis_ms(lou, ueb2, repeat_to(en, n)))
        print(f"{n:>8} | " + " | ".join(f"{t:>8.1f}ms" for t in times))


if __name__ == "__main__":
    main()
