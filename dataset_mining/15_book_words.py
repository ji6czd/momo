"""実際の文章（本など）を momo と tenji に読ませ、momo が読めない語を拾い出す。

拾った語で新しい例文を書くためのもの。元の文章は学習に使わない。

    .venv/Scripts/python 15_book_words.py ../samples            # フォルダの *.txt を全部
    .venv/Scripts/python 15_book_words.py 本.txt 別の本.txt

二つの読みが食い違った語を、basic_raw.tsv にその語がどの読みで何回出てくるかで分ける。

  dataset/mining_book.tsv            momo の読みでは一度も出てこない語。ほとんどが momo の誤読で、
                                     例文を書く候補
  dataset/mining_book_homograph.tsv  momo の読みでも出てくる語（詩=シ／ウタ など）。tenji の誤りが
                                     多く混じるので、例を見て選ぶ

どちらも出てきた回数の多い順、同じ回数なら確信度の低い順。列は
  回数・語・momo の読み・tenji の読み・確信度・学習データでの回数（momo の読み）・
  学習データでの回数（tenji の読み）・例・場所
で、「語」は辞書形、読みと確信度は、いちばん確信度の低かった所のもの。例はその前後の数文字で、
【 】がその語。tenji も間違えるので、読みは例文の注釈を確かめるときに人が決める。

漢数字は tenji の読みを使わないので数えない。二つとも同じ誤り方をした語は見つからない。

モデルは最後に学習した dataset/basic_data_7.mbm。環境変数 MOMO_MODEL_FILE で変えられる。
文章を変えずに再学習の前後で動かせば、最後に出る「食い違い」の数で効果を比べられる
（ただし、例文の語を拾った文章では良くなって当たり前なので、別の文章で比べる）。
"""

import argparse
import glob
import importlib.util
import io
import os
import re
import sys
from collections import Counter, defaultdict
from typing import NamedTuple

import momors_py
from _paths import DATASET, SCRIPT_DIR
from sudachipy import Dictionary, SplitMode

_spec = importlib.util.spec_from_file_location(
    "draft_annotation", os.path.join(SCRIPT_DIR, "11_draft_annotation.py")
)
draft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(draft)

RAW = os.path.join(DATASET, "basic_raw.tsv")
SINGLE_DICT = os.path.join(DATASET, "single_character_dic.tsv")
MODEL = os.environ.get("MOMO_MODEL_FILE") or os.path.join(DATASET, "basic_data_7.mbm")

CONTEXT = 12  # 例に付ける前後の文字数
MODES = {"A": SplitMode.A, "B": SplitMode.B, "C": SplitMode.C}  # 短い単位から
HEADER = (
    "回数\t語\tmomo\ttenji\t確信度\t学習（momoの読み）\t学習（tenjiの読み）\t例\t場所"
)

tokenizer = Dictionary(dict="full").tokenizer()


def is_kanji(unit: str) -> bool:
    """漢字を含むブロックか（`[飛沫]` や `[お母さん]` のまとまりも含む）。"""
    return bool(draft.KANJI_OR_NOMA.search(unit))


class Hit(NamedTuple):
    """食い違った語の、1回の出現。"""

    word: str  # 辞書形
    ours: str  # momo の読み（ブロックごとに `/` 区切り）
    theirs: str  # tenji の読み
    reading: str  # そのうち漢字の部分（同じ語をまとめる手がかり。活用語尾を含まない）
    confidence: float
    trained: tuple[int, int]  # basic_raw.tsv での回数（momo の読み、tenji の読み）
    example: str
    place: str


# --- 学習データにある語と読み ---------------------------------------------


def kanji_reading(units: list[str], readings: list[str]) -> str:
    """語の漢字の部分だけの読み。活用語尾と、読みの区切り方の違いは問わない。"""
    return "".join(r.strip("_") for u, r in zip(units, readings) if is_kanji(u))


def trained_words() -> Counter:
    """basic_raw.tsv の語を (単位, 辞書形, 漢字の読み) ごとに数える。"""
    counts: Counter = Counter()
    with io.open(RAW, encoding="utf-8-sig") as f:
        for line in f:
            cols = line.rstrip("\r\n").split("\t")
            if line.startswith("#") or len(cols) < 2:
                continue
            units = draft.raw_units(cols[0])
            readings, _ = draft.parse_segment(cols[1])
            if len(units) != len(readings):
                continue
            index, at = {0: 0}, 0
            for k, unit in enumerate(units, 1):
                at += len(unit)
                index[at] = k
            text = "".join(units)
            for mode, split in MODES.items():
                for m in tokenizer.tokenize(text, split):
                    a, b = index.get(m.begin()), index.get(m.end())
                    if a is None or b is None or not is_kanji(m.surface()):
                        continue
                    reading = kanji_reading(units[a:b], readings[a:b])
                    counts[mode, m.dictionary_form(), reading] += 1
    return counts


# --- 文章を読む -----------------------------------------------------------


def text_files(paths: list[str]) -> list[str]:
    """引数のファイル・フォルダ・`*` を含む名前を、テキストファイルの並びにする。"""
    files: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            path = os.path.join(path, "*.txt")
        found = sorted(glob.glob(path)) if "*" in path else [path]
        if not found or not all(map(os.path.isfile, found)):
            sys.exit(f"文章が見つからない: {path}")
        files += found
    return files


def read_text(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    for encoding in ("utf-8-sig", "cp932"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    sys.exit(f"文字コードがわからない（UTF-8 か Shift_JIS にする）: {path}")


def sentences_of(path: str) -> list[tuple[str, str]]:
    """漢字のある文を (場所, 文) で返す。"""
    out = []
    for no, line in enumerate(read_text(path).splitlines(), 1):
        # momo の区切りは原文の半角の空白をブロックに数えないので、全角にしておく
        for sentence in re.findall(r"[^。]+。?", re.sub(r"[ \t]+", "　", line.strip())):
            if draft.KANJI.search(sentence):
                out.append((f"{os.path.basename(path)}:{no}", sentence))
    return out


# --- 食い違いを語にまとめる -----------------------------------------------


def word_spans(sentence: str, index: dict[int, int]) -> list[list[tuple]]:
    """文を短い単位から順に割り、(単位, 開始, 終了, 辞書形) の並びを単位ごとに返す。"""
    levels = []
    for mode, split in MODES.items():
        spans = []
        for m in tokenizer.tokenize(sentence, split):
            a, b = index.get(m.begin()), index.get(m.end())
            if a is not None and b is not None:
                spans.append((mode, a, b, m.dictionary_form()))
        levels.append(spans)
    return levels


def smallest_word(levels: list[list[tuple]], units: list[str], wrong: list[int]):
    """食い違ったブロックをすべて含み、漢字が2字以上ある、いちばん短い語。

    性格的小品 の 小品 だけが違えば 小品、革命歌 の 歌 だけが違えば 革命歌 とする。
    """
    for spans in levels[:-1]:
        for span in spans:
            _, a, b, _ = span
            if a <= wrong[0] and wrong[-1] < b:
                if sum(map(is_kanji, units[a:b])) > 1:
                    return span
    return next(s for s in levels[-1] if s[1] <= wrong[0] and wrong[-1] < s[2])


def compare(
    place: str, sentence: str, predictor, tenji: dict, dic: dict, trained: Counter
) -> tuple[int, int, list[Hit]] | None:
    """1文を比べて (漢字の数, 食い違った漢字の数, 食い違った語) を返す。"""
    result = predictor.predict(sentence)
    blocks = draft.blocks_of(sentence)
    starts = [p for p, _ in blocks]
    units = [u for _, u in blocks]
    ours, spaces = draft.parse_segment(result.segmented)
    if len(ours) != len(units) or "error" in tenji:
        return None
    theirs, _ = draft.parse_segment(
        draft.annotate_tenji(sentence, result.segmented, tenji, tokenizer, dic)[0]
    )

    confidence = [1.0] * len(sentence)
    for kana, at, c in zip(result.kana, result.kana_to_source, result.confidences):
        if kana != " " and 0 <= at < len(sentence):
            confidence[at] = min(confidence[at], c)

    kanji = [k for k, u in enumerate(units) if is_kanji(u) and u not in draft.KANSUJI]
    differ = {k for k in kanji if ours[k] != theirs[k]}
    if not differ:
        return len(kanji), 0, []

    index = {p: k for k, p in enumerate([*starts, len(sentence)])}
    levels = word_spans(sentence, index)
    hits: list[Hit] = []
    count = 0
    for _, a, b, _ in levels[-1]:
        wrong = [k for k in range(a, b) if k in differ]
        if not wrong:
            continue
        mode, a, b, word = smallest_word(levels, units, wrong)
        span = units[a:b]
        mine = kanji_reading(span, ours[a:b])
        other = kanji_reading(span, theirs[a:b])
        if mine == other:
            continue  # 読みは同じで、字への分け方だけが違う
        count += len(wrong)
        begin, end = starts[a], starts[b] if b < len(starts) else len(sentence)
        hits.append(
            Hit(
                word,
                "/".join(ours[a:b]),
                "/".join(theirs[a:b]),
                other,
                min(confidence[starts[k]] for k in wrong),
                (trained[mode, word, mine], trained[mode, word, other]),
                f"{sentence[max(0, begin - CONTEXT) : begin]}【{sentence[begin:end]}】"
                f"{sentence[end : end + CONTEXT]}",
                place,
            )
        )
    return len(kanji), count, hits


def write_table(path: str, hits: list[Hit]) -> int:
    """同じ語で tenji の読みも同じものを1行にまとめて書き、行の数を返す。"""
    groups: dict[tuple, list[Hit]] = defaultdict(list)
    for hit in hits:
        groups[hit.word, hit.reading].append(hit)
    rows = sorted(
        ((len(g), min(g, key=lambda h: h.confidence)) for g in groups.values()),
        key=lambda row: (-row[0], row[1].confidence),
    )
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n")
        for n, h in rows:
            f.write(
                f"{n}\t{h.word}\t{h.ours}\t{h.theirs}\t{h.confidence:.2f}\t"
                f"{h.trained[0]}\t{h.trained[1]}\t{h.example}\t{h.place}\n"
            )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="実際の文章から、momo が読めない語を拾い出す"
    )
    parser.add_argument("paths", nargs="+", help="文章のファイルかフォルダ（*.txt）")
    parser.add_argument("--out-dir", default=DATASET, help="一覧を書く場所")
    parser.add_argument(
        "--tenji-runtime",
        default=os.environ.get("TENJI_RUNTIME", draft.TENJI_RUNTIME),
        help="tenji の WASM とモデルの場所",
    )
    args = parser.parse_args()

    sentences = [s for path in text_files(args.paths) for s in sentences_of(path)]
    if not sentences:
        sys.exit("漢字のある文が無い")
    predictor = momors_py.Predictor(MODEL)
    dic = draft.load_single_char_dict(SINGLE_DICT)
    results = draft.run_tenji([s for _, s in sentences], args.tenji_runtime)
    trained = trained_words()

    total = differ = skipped = 0
    hits: list[Hit] = []
    for (place, sentence), tenji in zip(sentences, results):
        found = compare(place, sentence, predictor, tenji, dic, trained)
        if found is None:
            skipped += 1
            continue
        total += found[0]
        differ += found[1]
        hits += found[2]

    unread = os.path.join(args.out_dir, "mining_book.tsv")
    homograph = os.path.join(args.out_dir, "mining_book_homograph.tsv")
    print(f"モデル: {MODEL}")
    print(f"文章: {len(sentences)}文、漢字 {total}字（漢数字を除く）")
    if skipped:
        print(f"比べられなかった文: {skipped}")
    print(f"食い違い: {differ}字（{100 * differ / max(1, total):.2f}%）")
    n = write_table(unread, [h for h in hits if not h.trained[0]])
    print(f"例文を書く候補: {n}語 → {unread}")
    n = write_table(homograph, [h for h in hits if h.trained[0]])
    print(f"読み分けの食い違い: {n}語 → {homograph}")


if __name__ == "__main__":
    main()
