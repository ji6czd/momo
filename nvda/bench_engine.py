"""組み立て済みアドオンの momo エンジンの読み込み時間と点訳の速さを測る（診断用）。

使い方: uv run --no-project -p 3.13 python -X utf8 nvda/bench_engine.py <テキストファイル> [--lines N]

テキストファイルは 1 行 1 文（タブがあれば 1 列目だけ使う）。NVDA は行が変わるたびに
その行を点訳し直すので、キャッシュを使わない 1 行の時間と、行をつなげた長い段落の時間を出す。
先に `task nvda` でアドオンを組み立てておくこと。
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

PLUGIN_DIR = (
    Path(__file__).resolve().parent
    / "build"
    / "addon"
    / "globalPlugins"
    / "momoBraille"
)
sys.path[:0] = [str(PLUGIN_DIR / "_lib"), str(PLUGIN_DIR)]

import momors_py
from engine import MODELS, MomoEngine


def read_lines(path: Path, limit: int) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.split("\t", 1)[0].strip()
        # 読みや点字の行（注釈）は飛ばし、漢字かな交じりの行だけを使う
        if text and any("一" <= c <= "鿿" for c in text):
            lines.append(text)
        if len(lines) >= limit:
            break
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("text", type=Path)
    parser.add_argument("--lines", type=int, default=300)
    args = parser.parse_args()
    lines = read_lines(args.text, args.lines)
    chars = sum(len(s) for s in lines)
    paragraph = "".join(lines)
    print(f"{len(lines)} 行・{chars} 字（平均 {chars / len(lines):.0f} 字/行）")

    for model in MODELS:
        start = time.perf_counter()
        engine = MomoEngine(momors_py, model, cacheSize=0)
        load_ms = (time.perf_counter() - start) * 1000

        per_line = []
        for text in lines:
            start = time.perf_counter()
            engine.translate(text, 0)
            per_line.append((time.perf_counter() - start) * 1000)
        total_s = sum(per_line) / 1000

        start = time.perf_counter()
        engine.translate(paragraph, 0)
        paragraph_ms = (time.perf_counter() - start) * 1000

        print(
            f"{model:>6}: 読み込み {load_ms:5.0f} ms・1 行 中央値 {statistics.median(per_line):.2f} ms"
            f"／最大 {max(per_line):.2f} ms・{chars / total_s:,.0f} 字/秒"
            f"・{len(paragraph)} 字の段落 {paragraph_ms:.0f} ms"
        )


if __name__ == "__main__":
    main()
