"""書いた例文が、元の文章（CC100・Wikipedia・本など）の写しになっていないかを調べる。

    .venv/Scripts/python 17_overlap_check.py ../dataset/sample_sentences.txt --corpus ../samples
    .venv/Scripts/python 17_overlap_check.py ../dataset/basic_raw.tsv --corpus ../eval/cc100_1k.txt 本.txt

例文のファイルは1行1文。タブがあれば1列目（原文）だけを見て、`#` の行と点字の行は飛ばす。
`--corpus` には語を拾うのに使った文章を全部渡す（フォルダなら中の *.txt を全部。UTF-8 か Shift_JIS）。

NFKC でそろえ、空白・記号・注釈の括弧（[] と {}）を除いてから、8字の並びを比べる。例文と元の文の
どちらか一方の並びの半分以上が、もう一方にもあれば「重なり」とする。元の文が例文に丸ごと入っている
場合も拾うため、どちらか一方でよい。除いたあとで8字に満たない文は、まったく同じときだけ拾う。
基準は chibi-yomi が学習データから評価文を除くのに使っているものと同じ。

重なった文は work/overlap.tsv に、続けて一致した字数の多い順で書く。決まり文句は短いので下に集まる。列は
  続けて一致した字数・割合・続けて一致した部分・例文の行・例文・元の文・元の文の場所
で、1つの例文につき、いちばん重なった元の文だけを出す。重なりがあれば終了コードは 1。

「よろしくお願いします」のような決まり文句も拾うので、直すかどうかは人が決める。言い換えた文や、
渡していない文章の写しは見つからない。
"""

import argparse
import codecs
import glob
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from difflib import SequenceMatcher
from typing import NamedTuple

from _paths import SP

GRAM = 8
DROP = re.compile(r"[\W_ー]")  # 空白と記号。ー は 〜 や ― と書き分けが揺れるので除く
BRAILLE = re.compile(r"[\u2800-\u28ff]")
SENTENCE = re.compile(r"[^。！？!?]+[。！？!?]*")


def norm(text: str) -> str:
    return DROP.sub("", unicodedata.normalize("NFKC", text))


def grams(text: str) -> set[str]:
    return {text[i : i + GRAM] for i in range(len(text) - GRAM + 1)}


class Hit(NamedTuple):
    ratio: float
    source: str  # 元の文
    place: str


class Examples:
    """例文の索引。元の文章は大きいので、索引は例文の側に作り、元の文は1つずつ流す。"""

    def __init__(self, sentences: list[str]):
        self.exact: dict[str, list[int]] = defaultdict(list)
        self.index: dict[str, list[int]] = defaultdict(list)
        self.sizes: list[int] = []
        for k, sentence in enumerate(sentences):
            n = norm(sentence)
            if n:
                self.exact[n].append(k)
            found = grams(n)
            self.sizes.append(len(found))
            for g in found:
                self.index[g].append(k)

    def overlaps(self, sentence: str) -> dict[int, float]:
        """元の文1つ -> {例文の番号: 割合}。割合は、短い側から見た重なり。"""
        n = norm(sentence)
        found = grams(n)
        counts = Counter(k for g in found for k in self.index.get(g, ()))
        out = {}
        for k, count in counts.items():
            ratio = count / min(len(found), self.sizes[k])
            if ratio >= 0.5:
                out[k] = ratio
        for k in self.exact.get(n, ()):
            out[k] = 1.0
        return out


def encoding_of(path: str) -> str:
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    for encoding in ("utf-8-sig", "cp932"):
        try:
            # 途中で切れた最後の字は誤りにしない
            codecs.getincrementaldecoder(encoding)().decode(head)
            return encoding
        except UnicodeDecodeError:
            pass
    sys.exit(f"文字コードがわからない（UTF-8 か Shift_JIS にする）: {path}")


def corpus_files(paths: list[str]) -> list[str]:
    out = []
    for path in paths:
        if os.path.isdir(path):
            found = sorted(glob.glob(os.path.join(glob.escape(path), "*.txt")))
        else:
            found = [path] if os.path.isfile(path) else []
        if not found:
            sys.exit(f"元の文章が見つからない: {path}")
        out += found
    return out


def corpus_sentences(path: str) -> Iterator[tuple[str, str]]:
    """(文, 場所) を順に返す。"""
    with open(path, encoding=encoding_of(path)) as f:
        for no, line in enumerate(f, 1):
            for sentence in SENTENCE.findall(line.strip()):
                yield sentence.strip(), f"{os.path.basename(path)}:{no}"


def read_examples(path: str) -> list[tuple[int, str]]:
    """(行番号, 原文) を返す。"""
    out = []
    with open(path, encoding="utf-8-sig") as f:
        for no, line in enumerate(f, 1):
            text = line.rstrip("\n").split("\t")[0].strip()
            if text and not text.startswith("#") and not BRAILLE.search(text):
                out.append((no, text))
    return out


def longest_run(a: str, b: str) -> str:
    a, b = norm(a), norm(b)
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    return a[m.a : m.a + m.size]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="例文が元の文章の写しになっていないかを、8字の並びの重なりで調べる"
    )
    parser.add_argument("examples", help="例文のファイル（.txt か .tsv）")
    parser.add_argument(
        "--corpus", nargs="+", required=True, help="元の文章のファイルかフォルダ"
    )
    parser.add_argument("--out", default=os.path.join(SP, "overlap.tsv"))
    args = parser.parse_args()

    examples = read_examples(args.examples)
    if not examples:
        sys.exit(f"例文が1つも無い: {args.examples}")
    index = Examples([text for _, text in examples])

    best: dict[int, Hit] = {}
    total = 0
    for path in corpus_files(args.corpus):
        for sentence, place in corpus_sentences(path):
            total += 1
            for k, ratio in index.overlaps(sentence).items():
                if k not in best or ratio > best[k].ratio:
                    best[k] = Hit(ratio, sentence, place)

    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("字数\t割合\t続けて一致した部分\t行\t例文\t元の文\t場所\n")
        rows = [(longest_run(examples[k][1], hit.source), k) for k, hit in best.items()]
        for run, k in sorted(rows, key=lambda row: (-len(row[0]), row[1])):
            (no, text), hit = examples[k], best[k]
            source = hit.source.replace("\t", " ")
            f.write(f"{len(run)}\t{hit.ratio:.2f}\t{run}\t{no}\t{text}\t{source}\t{hit.place}\n")

    print(f"例文 {len(examples):,} 文を、元の文章 {total:,} 文と比べた")
    print(f"重なり {len(best):,} 文 -> {args.out}")
    sys.exit(1 if best else 0)


if __name__ == "__main__":
    main()
