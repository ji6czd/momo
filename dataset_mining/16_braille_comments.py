"""basic_raw.tsv の文のすぐ下に、その読みの点字をコメント行として付ける（注釈の見直し用）。

    .venv/Scripts/python 16_braille_comments.py                # 付いている点字を今の読みに合わせる
    .venv/Scripts/python 16_braille_comments.py --check        # 書き換えずに、食い違いだけを知らせる
    .venv/Scripts/python 16_braille_comments.py --last 200     # 末尾の 200 文に付ける
    .venv/Scripts/python 16_braille_comments.py --from 13836 --to 14035   # この行の範囲の文に付ける
    .venv/Scripts/python 16_braille_comments.py --remove --last 200       # 外す（範囲が無ければ全部）

付く行は「# 」の後が点字だけの行：

    同じ桜並木でも、…	オナ/ジ/ /サクラ/ /ナミ/キ/デ/モ/、…
    # ⠊⠅⠐⠳⠀⠱⠩⠑⠀⠅⠷⠣⠐⠟⠾⠰…

`#` の行は createdata も BERT のデータ作りも読み飛ばすので、学習には影響しない。`#` があるので、
momo が点字にした原文の行と、点字ディスプレイの上でも区別がつく。

点字は読みから作った写しなので、読みを直したら（引数なしで）もう一度動かす。直した文の点字が
新しくなり、どの行が変わったかが出る。書き換えるのは「# と点字だけ」の行に限り、手で書いた
コメントには触らない。文のすぐ下にない点字（文だけを消した残りなど）は、知らせるだけで残す。

--last・--from・--to の行番号と文の数は、動かす前のファイルのもの。
"""

import argparse
import os
import re
import sys

import momors_py
from _paths import DATASET

RAW = os.path.join(DATASET, "basic_raw.tsv")
BRAILLE_COMMENT = re.compile(r"#[ 　]*[\u2800-\u28ff][\u2800-\u28ff 　]*")


def is_sentence(line: str) -> bool:
    """「原文 TAB 読み」の行か。"""
    return "\t" in line and not line.startswith("#")


def is_braille_comment(line: str) -> bool:
    """このスクリプトが付ける「# と点字だけ」の行か。"""
    return bool(BRAILLE_COMMENT.fullmatch(line.rstrip()))


def braille_comment(line: str, translator: momors_py.BrailleTranslator) -> str:
    """文の読みを点字にして、コメント行にする。`/` は区切り、`_` は桁合わせなので除く。"""
    kana = line.split("\t")[1].replace("/", "").replace("_", "")
    return "# " + translator.translate_japanese(kana).braille


def selected(lines: list[str], args: argparse.Namespace) -> set[int]:
    """範囲の引数に当たる文の、行の添字。範囲の引数が無ければ空。"""
    sentences = [i for i, line in enumerate(lines) if is_sentence(line)]
    if args.last is not None:
        return set(sentences[-args.last :]) if args.last else set()
    if args.first is None and args.to is None:
        return set()
    first, to = args.first or 1, args.to or len(lines)
    return {i for i in sentences if first <= i + 1 <= to}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="basic_raw.tsv の文の下に、読みの点字をコメント行で付ける"
    )
    parser.add_argument("--file", default=RAW, help="対象のファイル")
    parser.add_argument("--last", type=int, metavar="N", help="末尾の N 文")
    parser.add_argument(
        "--from", dest="first", type=int, metavar="行", help="この行から"
    )
    parser.add_argument("--to", type=int, metavar="行", help="この行まで")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="書き換えない")
    mode.add_argument("--remove", action="store_true", help="点字の行を外す")
    args = parser.parse_args()
    if args.last is not None and (args.first is not None or args.to is not None):
        parser.error("--last と --from / --to は一緒に使えない")
    if args.last is not None and args.last < 0:
        parser.error("--last は 0 以上")

    with open(args.file, encoding="utf-8", newline="") as f:
        text = f.read()
    if "\r" in text:
        sys.exit("改行が LF でない")
    lines = text.removesuffix("\n").split("\n")
    targets = selected(lines, args)
    ranged = args.last is not None or args.first is not None or args.to is not None

    translator = momors_py.BrailleTranslator()
    out: list[str] = []
    added = removed = kept = 0
    changed: list[str] = []
    orphans: list[int] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        if not is_sentence(line):
            if is_braille_comment(line):
                orphans.append(i)
            continue
        sentence = i - 1
        old = lines[i] if i < len(lines) and is_braille_comment(lines[i]) else None
        if old is not None:
            i += 1
        if args.remove and (sentence in targets or not ranged):
            removed += old is not None
            continue
        if old is None and sentence not in targets:
            continue
        new = braille_comment(line, translator)
        if old is None:
            added += 1
        elif old != new:
            changed.append(f"{i}行 {line.split(chr(9))[0][:24]}\n  前 {old}\n  今 {new}")
        else:
            kept += 1
        out.append(new)

    for c in changed:
        print(c)
    print(
        f"点字の行: 付けた {added}・作り直した {len(changed)}・そのまま {kept}・外した {removed}"
    )
    if orphans:
        print("文のすぐ下にない点字の行（そのまま残した）:", *orphans)
    result = "\n".join(out) + "\n"
    if args.check:
        print("--check なので書き換えていない")
    elif result != text:
        temporary = args.file + ".tmp"
        with open(temporary, "w", encoding="utf-8", newline="") as f:
            f.write(result)
        os.replace(temporary, args.file)


if __name__ == "__main__":
    main()
