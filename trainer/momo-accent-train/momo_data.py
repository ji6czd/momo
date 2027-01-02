"""braille_basic_raw.tsv の注釈を、読み上げの拍の並びにする。

数字・記号・英字の読みは `momors-speech` に任せる（`cargo run --example morae`）。
推論と同じ処理を通すので、学習と推論で拍がずれない。
"""

import contextlib
import io
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from momo_train.features import LABEL_CONTINUE, LABEL_SKIP
from momo_train.name_dict import parse_name_marks
from momo_train.trainer import process_line_to_tsv

ROOT = Path(__file__).resolve().parents[2]
ACCENTS = ROOT / "dataset/accent_basic_raw.tsv"
BREATH = {"Bracket", "Symbol", "Comma", "Sentence", "Question"}
NUMERALS = {"KANJI", "JAPANESE_NUMERIC"}  # 「二十三」の 十 など、読まない位取りの字
ENDS = {"Sentence", "Question"}


@dataclass
class Word:
    """momo のマスあけと記号で区切った、ひと続きの仮名。"""

    moras: list[str]
    sources: list[int]  # 拍ごとの、原文の文字位置
    pause: str  # 後の区切り（Rust の Pause の名前。疑問文の終わりは Question）
    scores: list[list[float]] | None = None  # Rust で計算した点数（確かめるときだけ）


def annotation(line: str) -> tuple[str, str, list[int]]:
    """「原文 TAB 読み」の行 → 原文、momo の出力と同じ形の仮名、仮名ごとの原文の位置。"""
    text = parse_name_marks(line.split("\t")[0].strip())[0]
    with contextlib.redirect_stdout(io.StringIO()):  # 注釈の点検の警告は createdata で見る
        rows = [row.split("\t") for row in process_line_to_tsv(line, 0, {})]
    kana, sources = "", []
    space = False
    end = 0
    for char, label, kind, index, *_ in rows:
        at = int(index)
        if label != LABEL_CONTINUE and (space or (kana and text[end:at].isspace())):
            kana += " "
            sources.append(at)
            space = False
        space |= "+S" in label
        end = at + 1
        label = label.replace("+S", "")
        if label == LABEL_SKIP and kind not in NUMERALS:
            label = char  # 英字と記号は、そのまま出る
        if label not in (LABEL_CONTINUE, LABEL_SKIP):
            kana += label
            sources += [at] * len(label)
    # `[今日]` は、まとめて読む字の印。原文には無いので取り除く。
    marks = {i for m in re.finditer(r"\[.*?\]", text) for i in (m.start(), m.end() - 1)}
    place = [i - sum(m < i for m in marks) for i in range(len(text))]
    clean = "".join(c for i, c in enumerate(text) if i not in marks)
    return clean, kana, [place[i] for i in sources]


def morae(lines: list[str], *args: str) -> list[list[Word]]:
    """`examples/morae.rs` を通す。"""
    done = subprocess.run(
        ["cargo", "run", "--quiet", "--release", "-p", "momors-speech"]
        + ["--example", "morae", "--", *args],
        input="".join(f"{x}\n" for x in lines),
        cwd=ROOT / "momors", stdout=subprocess.PIPE, encoding="utf-8", check=True,
    )
    replies = done.stdout.splitlines()
    assert len(replies) == len(lines), (len(replies), len(lines))
    return [[Word(*w) for w in json.loads(r)] for r in replies]


def utterances(words: list[Word]) -> list[tuple[int, list[Word]]]:
    """読み上げは1文ずつなので、行を文に分ける。文の始まりの拍の位置と、その語。"""
    out: list[tuple[int, list[Word]]] = [(0, [])]
    for w in words:
        start, part = out[-1]
        part.append(w)
        if w.pause in ENDS:
            out.append((start + sum(len(x.moras) for x in part), []))
    return [(start, part) for start, part in out if any(w.moras for w in part)]


def load(
    raw: Path = ROOT / "dataset/braille_basic_raw.tsv", accent: Path | None = None
) -> list[tuple[str, list[Word]]]:
    """braille_basic_raw.tsv の注釈どおりの読み。`accent`（.mba）を渡すと、Rust で計算した点数も付ける。"""
    lines = [x for x in raw.read_text(encoding="utf-8").splitlines() if x.strip() and x[0] != "#"]
    data = [annotation(line) for line in lines]
    extra = ["-", str(accent.resolve())] if accent else []
    words = morae([f"{t}\t{k}\t{','.join(map(str, s))}" for t, k, s in data], *extra)
    return [(t, w) for (t, *_), w in zip(data, words)]


def predict(texts: list[str], model: Path = ROOT / "dataset/braille_basic_large.mbm") -> list[list[Word]]:
    """momo が推定した読み。"""
    return morae(texts, str(model))


def load_accents() -> dict[str, tuple[int, str]]:
    """アクセントのマスター（accent_basic_raw.tsv）。原文 → (行番号, アクセント)。"""
    out: dict[str, tuple[int, str]] = {}
    for number, line in enumerate(ACCENTS.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line[0] == "#":
            continue
        text, tab, accent = line.partition("\t")
        if not tab or "\t" in accent:
            raise SystemExit(f"{ACCENTS.name} の {number} 行目：「原文 TAB アクセント」の形ではありません")
        if text in out:
            raise SystemExit(f"{ACCENTS.name} の {number} 行目：{out[text][0]} 行目と同じ文です")
        out[text] = number, accent
    return out


def read_accent(words: list[Word], accent: str) -> dict[tuple[int, int], int]:
    """マスターの1文のアクセント → 使える句だけの (始まり, 終わり) → 下がる拍。

    書き方の誤りや、注釈の読みとの食い違いがあれば ValueError。
    """
    moras = [m for w in words for m in w.moras]
    breaths, n = set(), 0
    for w in words:
        n += len(w.moras)
        if n and w.pause in BREATH:
            breaths.add(n)
    out = {}
    at = start = nucleus = 0
    known = True
    marked = set()

    def close() -> None:
        nonlocal start, nucleus
        if known and at > start:
            out[start, at] = nucleus
        start, nucleus = at, 0

    i = 0
    while i < len(accent):
        c = accent[i]
        if at < len(moras) and accent.startswith(moras[at], i):
            i += len(moras[at])
            at += 1
            continue
        here = f"「{accent[max(0, i - 8) : i]}」の後"
        if c == "'":
            if at == start:
                raise ValueError(f"{here}：句の頭に ' があります")
            if nucleus:
                raise ValueError(f"{here}：1つの句に ' が2つあります")
            nucleus = at - start
        elif c in "|、。？[]":
            close()
            if c in "[]":
                known = c == "]"
            elif c != "|":
                marked.add(at)
        else:
            want = f"「{moras[at]}」" if at < len(moras) else "文の終わり"
            raise ValueError(f"{here}：注釈では{want}ですが「{c}」です")
        i += 1
    close()
    if at != len(moras):
        raise ValueError(f"注釈の「{''.join(moras[at : at + 8])}」から後がありません")
    if wrong := sorted(marked ^ breaths):
        before = "".join(moras[max(0, wrong[0] - 8) : wrong[0]])
        raise ValueError(f"「{before}」の後：、。？ の有無が注釈と違います")
    return out
