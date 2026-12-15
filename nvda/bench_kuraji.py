"""日本語版 NVDA の点訳エンジン libkuraji と momo の速さを比べる（診断用）。

使い方: uv run --no-project -p 3.13 python -X utf8 nvda/bench_kuraji.py [--nvda "C:/Program Files/NVDA"] [--lines 500]

インストール済みの NVDA の library.zip から libkuraji（とその MeCab の包み）をそのまま読み込み、
louisHelper から呼ばれるのと同じ translator2.translate を測る。momo は組み立て済みアドオンの engine。
日本語は dataset/basic_raw.tsv の第 1 列（原文）の、漢字を含む行から等間隔に --lines 行を取る
（0 なら全部。読み方は bench_text.py）。これを 1 行ずつ、またはつなげて長い 1 行にして点訳する。
--sentences で別の TSV（第 1 列が原文）やテキストも渡せる。
先に `task nvda` でアドオンを組み立てておくこと（日本語版 NVDA 2026.1 以降が入っていれば動く）。

libkuraji は MeCab の形態素を 1 回に 1000 個までしか受け取らない（mecab.py の FECOUNT）。
それを超える行は、超えたぶんが点字にならない。長い行では、点字になった原文の字数も出す。
"""

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "nvda" / "build" / "addon" / "globalPlugins" / "momoBraille"
sys.path[:0] = [str(PLUGIN_DIR / "_lib"), str(PLUGIN_DIR)]

import momors_py
from bench_text import DEFAULT_SENTENCES, japanese_lines
from engine import MomoEngine

MODELS = ("large", "medium", "small")
LONG_SIZES = (100, 500, 1000, 1500, 2000, 8000, 65536)


def quiet(_msg: str) -> None:
    pass


def load_kuraji(nvda_dir: Path):
    """インストール済み NVDA の libkuraji を読み込み、点訳関数を返す。"""
    library = nvda_dir / "library.zip"
    jtalk = nvda_dir / "synthDrivers" / "jtalk"
    sys.path[:0] = [str(library / "synthDrivers" / "jtalk"), str(library)]
    os.add_dll_directory(str(nvda_dir))
    os.add_dll_directory(str(jtalk))
    import mecab
    import mecabAnalyzer

    mecabAnalyzer.jtalk_dir = jtalk
    mecabAnalyzer.dic_dir = jtalk / "dic"
    mecabAnalyzer.user_dics = []
    import translator2

    translator2.initialize(logwrite=quiet)

    def translate(text: str):
        return translator2.translate(text, cursorPos=0, logwrite=quiet, nabcc=False)

    translate("準備")
    return translate, mecab.FECOUNT


def elapsed_ms(func, text: str) -> float:
    start = time.perf_counter()
    func(text)
    return (time.perf_counter() - start) * 1000


def covered(translate, text: str) -> int:
    """点字になった原文の字数（点字から指される原文の位置の最大＋1）。"""
    _braille, braille_to_raw, _raw_to_braille, _cursor = translate(text)
    return max(braille_to_raw, default=-1) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nvda", type=Path, default=Path("C:/Program Files/NVDA"))
    parser.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCES)
    parser.add_argument("--lines", type=int, default=500, help="使う行数（0 なら全部）")
    args = parser.parse_args()

    kuraji, fecount = load_kuraji(args.nvda)
    engines = {m: MomoEngine(momors_py, m, cacheSize=0) for m in MODELS}
    for engine in engines.values():
        engine.translate("準備")
    contenders = [("kuraji", kuraji)] + [
        (f"momo {m}", e.translate) for m, e in engines.items()
    ]

    lines = japanese_lines(args.sentences, args.lines)
    chars = sum(map(len, lines))
    print(f"1 行ずつ（{len(lines)} 行、平均 {chars / len(lines):.0f} 字）")
    for name, func in contenders:
        times = sorted(elapsed_ms(func, line) for line in lines)
        p95 = times[int(len(times) * 0.95)]
        rate = chars / (sum(times) / 1000)
        print(
            f"  {name:>12}: 中央値 {statistics.median(times):6.2f} ms  95% {p95:6.2f} ms"
            f"  最大 {max(times):6.2f} ms  {rate:>9,.0f} 字/秒"
        )

    joined = "".join(lines)
    print(
        f"長い 1 行（kuraji は形態素 {fecount} 個まで。「点字になった字数」は kuraji の分）"
    )
    for size in LONG_SIZES:
        text = (joined * (size // len(joined) + 1))[:size]
        cells = " | ".join(
            f"{name} {elapsed_ms(func, text):8.1f} ms" for name, func in contenders
        )
        print(f"  {size:>6} 字: {cells} | 点字になった字数 {covered(kuraji, text):>6}")


if __name__ == "__main__":
    main()
