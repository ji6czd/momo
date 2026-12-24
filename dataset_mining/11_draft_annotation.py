#!/usr/bin/env python
"""例文から、レビュー用の4行形式の下書きを作る。

    原文 → momo で下書き → Sudachi の読みで文字ごとに割り当て直す
                         → （--bert）BERT 読みモードの読みに差し替える
                         → （--tenji）google/tenji の読みに差し替える

momo の読み列は原文と同じブロック数で返るので、マスあけの位置はそのまま使う。
読みのほうは Sudachi が語ごとに与える読みを正とし、それを
`single_character_dic.tsv` の候補で1文字ずつに配り直す。配り方が一意に決まらない
語と、熟字訓が疑われる語には印を付けて別ファイルに出す。

`--bert` を付けると、Sudachi の代わりに momo の BERT 読みモード
（`$MOMO_DATASET_DIR/momo-bert`）で直す。BERT は漢字の読みを1文字ずつ候補から
選ぶので配り直しは要らず、下書きと食い違った語にだけ印を付ける。

`--tenji` を付けると、google/tenji の読みと文字ごとの対応で直す。node.js で WASM 版を
動かす（`tenji_batch.cjs`）。学習データに無い漢字も読めて長音も ー で返るので、
未収録漢字の例文にはこれを使う。Sudachi は照合の相手に回り、食い違った語に印を付ける。
マスあけと漢数字は momo の下書きのまま。

どちらの場合も、できた読み列の漢字と読みの対応がずれていないかを `basic_raw.tsv`
の実績と比べ、疑わしい箇所に `ずれの疑い` の印を付ける（読みは直さない）。

出力は1件につき4行。空行で件を区切る。

    1行目: 原文
    2行目: 原文を momo で分割したかな（修正前）
    3行目: 4行目を点訳した点字
    4行目: 自動修正したかな

2行目と4行目は同じ書式なので、並べれば読みの直った箇所が見える。マスあけは
2行目から引き継ぐだけで直していないので、境界判定の失敗はこの形で見つける。
3行目は直したあとの読みが点字でどう出るかで、数符やマスあけの確認に使う。

使い方:

    python 11_draft_annotation.py dataset/sample_sentences.txt out.txt

    # 要確認の行だけを別に受け取る
    python 11_draft_annotation.py in.txt out.txt --review review.tsv

    # Sudachi の代わりに BERT 読みモードで直す
    python 11_draft_annotation.py in.txt out.txt --bert --review review.tsv

    # tenji の読みで直し、Sudachi と食い違う語に印を付ける
    python 11_draft_annotation.py in.txt out.txt --tenji --review review.tsv

準備（このディレクトリは uv プロジェクト。momo-train の依存には入れない）:

    uv sync

書式は docs/dataset_raw_rule.md に従う。原文1文字が1ブロック、拗音などの
小書き仮名は前の文字に付いて1ブロック、マスあけは読み側の空ブロック `/ /`。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

try:
    import momors_py
except ImportError:  # pragma: no cover
    sys.exit("momors_py が要る: uv pip install momors-py")

try:
    from sudachipy import Dictionary, SplitMode
except ImportError:  # pragma: no cover
    sys.exit("sudachipy が必要です: uv add sudachipy sudachidict_full")


# --- 文字種 ---------------------------------------------------------------

KANJI = re.compile(r"[㐀-鿿豈-﫿]")
PUNCT = re.compile(r"[、。・！？「」『』（）〔〕…—－]")
# 拗音などの小書き仮名は前の文字と1ブロックになる。促音の っ は独立した
# ブロックなので、ここには入れないこと（basic_raw.tsv は ナ/ッ/タ と書く）。
SMALL_KANA = set("ぁぃぅぇぉゃゅょゎァィゥェォャュョヮ")
KANSUJI = set("一二三四五六七八九十百千万億兆〇零")

# 促音・小書き仮名・長音符は前のモーラに付く
MORA_TAIL = set("ャュョァィゥェォヮーッ")

# 漢字1字の読みがこの字で始まることはない。始まっていれば前の字とずれている
NOT_AT_HEAD = set("ンッーャュョァィゥェォヮ")

# 連濁・半濁・促音便の変種を作るための対応
VOICED = dict(
    zip(
        "カキクケコサシスセソタチツテトハヒフヘホ",
        "ガギグゲゴザジズゼゾダヂヅデドバビブベボ",
    )
)
SEMI_VOICED = dict(zip("ハヒフヘホ", "パピプペポ"))

# 助詞の は・へ・を は点字では ワ・エ・ヲ と書く
PARTICLE_READING = {"は": "ワ", "へ": "エ", "を": "ヲ"}

# 長音に畳む対象。オ段・ウ段の直後の「ウ」を「ー」にする
O_ROW = set("オコソトノホモヨロヲゴゾドボポョ")
U_ROW = set("ウクスツヌフムユルグズヅブプュ")


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def longify(reading: str) -> str:
    """オ段・ウ段の直後のウを長音符に畳む。語をまたいで適用しないこと。"""
    out: list[str] = []
    for c in reading:
        if c == "ウ" and out and (out[-1] in O_ROW or out[-1] in U_ROW):
            out.append("ー")
        else:
            out.append(c)
    return "".join(out)


def token_reading(token) -> str:
    """Sudachi の語の読みを、点字の書き方（長音は ー）に直す。

    終止形・連体形の動詞の語尾は長音にしない（思う → オモウ）。意志形の う は
    長音なので畳む（思おう → オモオー）。
    """
    reading = token.reading_form()
    pos = token.part_of_speech()
    if pos[0] == "動詞" and pos[5].startswith(("終止形", "連体形")):
        if token.surface() == "言う":
            return "イウ"  # Sudachi は終止形に ユウ を返す
        if reading.endswith("ウ"):
            return longify(reading[:-1]) + "ウ"
    return longify(reading)


def reading_variants(reading: str) -> list[str]:
    """連濁・半濁・促音便で姿を変えた読みを列挙する。"""
    found = {reading}
    if reading:
        head = reading[0]
        if head in VOICED:
            found.add(VOICED[head] + reading[1:])
        if head in SEMI_VOICED:
            found.add(SEMI_VOICED[head] + reading[1:])
    if len(reading) > 1 and reading[-1] in "クキチツ":
        found.add(reading[:-1] + "ッ")
    return sorted(found)


# --- 辞書 -----------------------------------------------------------------


def load_single_char_dict(path: str) -> dict[str, list[str]]:
    """single_character_dic.tsv を読む。漢字 → 読み候補（頻度順）。"""
    table: dict[str, list[str]] = {}
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                table[parts[0]] = [p for p in parts[1:] if p]
    return table


# --- ブロック分け ---------------------------------------------------------


def blocks_of(
    text: str, start: int = 0, end: int | None = None
) -> list[tuple[int, str]]:
    """原文をブロックに割る。小書き仮名は直前の文字に付ける。

    返り値は (原文の開始位置, ブロック文字列) の並び。
    """
    end = len(text) if end is None else end
    out: list[tuple[int, str]] = []
    i = start
    while i < end:
        j = i + 1
        while j < end and text[j] in SMALL_KANA:
            j += 1
        out.append((i, text[i:j]))
        i = j
    return out


def mora_boundaries(reading: str, max_mora: int = 4) -> list[int]:
    """reading を頭から1〜max_moraモーラ取ったときの終端位置を列挙する。"""
    out: list[int] = []
    k, n = 0, 0
    while k < len(reading) and n < max_mora:
        k += 1
        while k < len(reading) and reading[k] in MORA_TAIL:
            k += 1
        n += 1
        out.append(k)
    return out


# --- 読みをブロックへ配る -------------------------------------------------


def split_reading(
    units: list[str], reading: str, dic: dict[str, list[str]], cap: int = 200
) -> list[tuple[int, tuple[str, ...]]]:
    """語の読みをブロックごとに配る解を全部返す。

    返り値は (辞書に無い読みを当てた数, ブロックごとの読み) の並び。
    辞書の候補で説明できる解を優先したいので、呼び出し側でこの数の
    最小値だけを採る。
    """
    solutions: list[tuple[int, tuple[str, ...]]] = []
    n = len(units)

    def walk(i: int, rest: str, acc: list[str], free: int) -> None:
        if len(solutions) >= cap:
            return
        if i == n:
            if not rest:
                solutions.append((free, tuple(acc)))
            return
        unit = units[i]
        head = unit[0]
        if not KANJI.match(head):
            # かな・記号はそのまま照合する。う・い は長音符にもなる
            kana = to_katakana(unit)
            for cand in [kana, "ー"] if kana in ("ウ", "イ") else [kana]:
                if rest.startswith(cand):
                    walk(i + 1, rest[len(cand) :], acc + [cand], free)
            return
        # longify は漢字の境目をまたいで畳むので、読みの先頭に来た長音符は ウ に
        # 戻す（小売 → コ/ーリ ではなく コ/ウリ）
        if rest.startswith("ー"):
            rest = "ウ" + rest[1:]
        if rest[:1] in NOT_AT_HEAD:
            return  # 前の漢字の読みが短すぎる（珊瑚 → サ/ンゴ）
        seen: set[str] = set()
        for cand in dic.get(head, ()):
            for v in reading_variants(cand):
                if v in seen:
                    continue
                seen.add(v)
                # 湖（ミズウミ）のように辞書が ウ のまま持つ読みは、畳んだ形で
                # 照合して辞書のほうを採る
                if rest.startswith(longify(v)):
                    walk(i + 1, rest[len(v) :], acc + [v], free)
        # 辞書に無い読み。モーラ単位で切って当ててみる
        for e in mora_boundaries(rest):
            piece = rest[:e]
            if piece in seen:
                continue
            walk(i + 1, rest[e:], acc + [piece], free + 1)

    walk(0, reading, [], 0)
    return solutions


def best_split(
    units: list[str], reading: str, dic: dict[str, list[str]]
) -> tuple[tuple[str, ...] | None, int, int]:
    """最良の解を1つ返す。(読み, 辞書に無い読みの数, 同点の解の数)。"""
    sols = split_reading(units, reading, dic)
    if not sols:
        return None, 0, 0
    fewest = min(free for free, _ in sols)
    tied = {ass for free, ass in sols if free == fewest}
    return sorted(tied)[0], fewest, len(tied)


# --- 漢字と読みのずれの点検 -----------------------------------------------

KANJI_OR_NOMA = re.compile(r"[㐀-鿿豈-﫿々]")


def raw_units(source: str) -> list[str]:
    """basic_raw.tsv の原文をブロックに割る。`[]` は1ブロック、`{}` は印なので外す。"""
    out: list[str] = []
    for group, latin, rest in re.findall(
        r"\[([^\]]*)\]|([A-Za-z]+)|([^\[A-Za-z]+)", re.sub(r"[{}]", "", source)
    ):
        if group or latin:
            out.append(group or latin)
        else:
            out.extend(blk for _, blk in blocks_of(rest))
    return out


def load_reading_counts(path: str) -> dict[str, Counter]:
    """basic_raw.tsv から、漢字1字ごとに読みの出現回数を数える。"""
    counts: dict[str, Counter] = defaultdict(Counter)
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\r\n").split("\t")
            if line.startswith("#") or len(cols) < 2:
                continue
            units = raw_units(cols[0])
            readings, _ = parse_segment(cols[1])
            if len(units) != len(readings):
                continue
            for unit, reading in zip(units, readings):
                if len(unit) == 1 and KANJI_OR_NOMA.match(unit):
                    counts[unit][reading] += 1
    return counts


def likelier_split(
    units: list[str], readings: list[str], counts: dict[str, Counter]
) -> list[str] | None:
    """読みの区切りを動かしたほうが実績に合うなら、その配り方を返す。"""

    def score(unit: str, reading: str) -> float:
        seen = counts.get(unit, Counter())
        return math.log((seen[reading] + 0.02) / (sum(seen.values()) + 1))

    whole = "".join(readings)
    best = sum(map(score, units, readings)) + 1e-9
    found: list[str] | None = None

    def walk(i: int, at: int, acc: list[str], total: float) -> None:
        nonlocal best, found
        if i == len(units):
            if at == len(whole) and total > best:
                best, found = total, acc
            return
        if at >= len(whole) or whole[at] in NOT_AT_HEAD:
            return
        for end in range(at + 1, min(len(whole), at + 6) + 1):
            piece = whole[at:end]
            walk(i + 1, end, acc + [piece], total + score(units[i], piece))

    walk(0, 0, [], 0.0)
    return found


def check_alignment(
    sentence: str, segment: str, counts: dict[str, Counter]
) -> list[str]:
    """漢字と読みの対応がずれていそうな箇所を、印の並びで返す。

    見るのは、読みの出だしにあり得ない字と、漢字の続きの中で区切りを動かした
    ほうが実績に合う箇所。区切りが正しくて読みだけが違う誤りは見つからない。
    実績の無い漢字どうしの続きは、出だしの字でしか見分けられない。
    """
    units = [blk for _, blk in blocks_of(sentence)]
    readings, spaces = parse_segment(segment)
    if len(units) != len(readings):
        return []  # 食い違いは annotate が知らせている

    def checkable(k: int) -> bool:
        # 数字で書く漢数字と `_` は配り直せないので、そこで続きを切る
        return bool(KANJI_OR_NOMA.match(units[k])) and not re.match(
            r"[0-9_]", readings[k]
        )

    flags: list[str] = []
    k = 0
    while k < len(units):
        if not checkable(k):
            k += 1
            continue
        end = k + 1
        while end < len(units) and checkable(end) and end not in spaces:
            end += 1
        run, given = units[k:end], readings[k:end]
        better = likelier_split(run, given, counts)
        if better or any(r[:1] in NOT_AT_HEAD for r in given):
            hint = f"→{'/'.join(better)}" if better else ""
            flags.append(f"ずれの疑い:{''.join(run)}={'/'.join(given)}{hint}")
        k = end
    return flags


# --- momo の下書き --------------------------------------------------------

# 同梱モデルの呼び名 → momors_py に同梱されたファイル（`momo --model` と同じ対応）
BUNDLED_MODELS = {
    "small": "basic_data_4.mbm",
    "medium": "basic_data_7_compact.mbm",
    "large": "basic_data_7.mbm",
}


def build_predictor(
    model_name: str,
    model_file: str | None,
    single_dict: str | None,
    bert: str | None = None,
):
    """momors_py の予測器を作る。`PredictionResult.segmented` は
    `momo --segment` の出力と同じ書式で返る。

    `bert` にモデルのディレクトリを渡すと BERT 読みモードになる。`from_bundled` は
    BERT を受け付けないので、同梱モデルもパスで渡す。
    """
    single_dict = single_dict or None
    if bert:
        model = model_file or os.path.join(
            os.path.dirname(momors_py.__file__), BUNDLED_MODELS[model_name]
        )
        predictor = momors_py.Predictor(model, single_char_dict=single_dict, bert=bert)
        unknown = predictor.bert_unknown_labels
        if unknown:
            print(
                f"警告: BERT のラベル {len(unknown)} 個が読みモデルに無いため使わない"
                f"（例: {' '.join(unknown[:5])}）",
                file=sys.stderr,
            )
        return predictor
    if model_file:
        return momors_py.Predictor(model_file, single_char_dict=single_dict)
    return momors_py.Predictor.from_bundled(model_name, single_char_dict=single_dict)


def bert_dir() -> str:
    """BERT 読みモードのモデル。`momo --bert` と同じく `$MOMO_DATASET_DIR/momo-bert` を読む。"""
    base = os.environ.get("MOMO_DATASET_DIR")
    if not base:
        sys.exit("--bert には環境変数 MOMO_DATASET_DIR が要る")
    path = os.path.join(base, "momo-bert")
    if not os.path.isdir(path):
        sys.exit(
            f"BERT モデルのディレクトリが見つからない: {path}（momo-bert-*.zip を展開して置く）"
        )
    return path


def is_readable(block: str) -> bool:
    """かなか漢字のブロックか。数字・英字・記号は読みを差し替えない。"""
    return bool(re.match(r"[ぁ-ゖァ-ヺー]", block) or KANJI_OR_NOMA.match(block))


def parse_segment(line: str) -> tuple[list[str], set[int]]:
    """momo の読み列を (ブロックごとの読み, 空ブロックが入る位置) に分ける。"""
    readings: list[str] = []
    spaces: set[int] = set()
    for tok in line.split("/"):
        if tok == " ":
            spaces.add(len(readings))
        else:
            readings.append(tok)
    return readings, spaces


def to_kana(reading_line: str) -> str:
    """読み列を点訳器に渡せるかな文字列にする。

    区切りの `/` を落とすだけでよい。空ブロックは ` ` という要素なので、
    そのままマスあけの空白として残る。
    """
    return "".join(reading_line.split("/"))


def render(readings: list[str], spaces: set[int]) -> str:
    """ブロックごとの読みを basic_raw.tsv の読み列に組み立てる。"""
    out: list[str] = []
    for i, r in enumerate(readings):
        if i in spaces:
            out.append(" ")
        out.append(r)
    if len(readings) in spaces:
        out.append(" ")
    return "/".join(out)


# --- 1文の注釈 ------------------------------------------------------------


def annotate(
    sentence: str, segment: str, tokenizer, dic: dict[str, list[str]]
) -> tuple[str, list[str]]:
    """1文の読み列と、人が見るべき理由の並びを返す。"""
    units = blocks_of(sentence)
    draft, spaces = parse_segment(segment)
    if len(draft) != len(units):
        return segment, ["momoの下書きとブロック数が合わない"]

    readings = list(draft)  # 既定は momo の下書き
    flags: list[str] = []
    index = {pos: k for k, (pos, _) in enumerate(units)}
    at = 0

    for token in tokenizer.tokenize(sentence, SplitMode.A):
        surface = token.surface()
        start, at = at, at + len(surface)
        if not surface.strip():
            continue
        if PUNCT.fullmatch(surface):
            for pos, blk in blocks_of(sentence, start, start + len(surface)):
                readings[index[pos]] = blk
            continue

        span = blocks_of(sentence, start, start + len(surface))
        if any(c in KANSUJI for _, blk in span for c in blk):
            # 漢数字の読みは数字で書く慣例（一歩 → 1/ポ）。Sudachi はかなで返す
            # ので上書きすると壊れる。momo の下書きを残して人に回す。
            flags.append(f"漢数字:{surface}")
            continue

        reading = token_reading(token)
        if token.part_of_speech()[0] == "助詞" and surface in PARTICLE_READING:
            reading = PARTICLE_READING[surface]

        if len(span) == 1:
            # 1字語は配り直す余地がないぶん、Sudachi の読みをそのまま信じることに
            # なる。訓読みの多い漢字ではここが弱く、鉢をバチ、膿をノウ と誤る。
            # momo と食い違ったら必ず人に回す。候補が1つしかない字でも、Sudachi
            # 側が新しい読みを持ち込んでいる場合があるので条件を絞らない。
            # 辞書が ウ のまま持つ読みは辞書に合わせる（湖 → ミズウミ）。
            for cand in dic.get(surface, ()):
                if longify(cand) == reading:
                    reading = cand
            before = draft[index[span[0][0]]]
            if before != reading:
                flags.append(f"1字語の食い違い:{surface} momo={before}/辞書={reading}")
            readings[index[span[0][0]]] = reading
            continue

        picked, free, tied = best_split([b for _, b in span], reading, dic)
        if picked is None:
            flags.append(f"分割不能:{surface}={reading}")
            continue
        before = tuple(draft[index[pos]] for pos, _ in span)
        if tied > 1:
            flags.append(f"複数解:{surface}={reading}")
        elif free >= 2:
            flags.append(f"熟字訓の疑い:{surface}={reading}")
        elif free == 1:
            flags.append(f"新しい読み:{surface}={reading}")
        elif picked != before:
            # 新しい読みを持ち込まないのに momo と食い違うのは、文脈による
            # 読み分けで割れている合図。市場をイチバと読むかシジョーと読むかの類。
            flags.append(
                f"読み分けの食い違い:{surface} momo={'/'.join(before)}/辞書={'/'.join(picked)}"
            )
        for (pos, _), r in zip(span, picked):
            readings[index[pos]] = r

    return render(readings, spaces), flags


def annotate_bert(sentence: str, segment: str, corrected: str) -> tuple[str, list[str]]:
    """BERT 読みモードの読み列で下書きを直す。返り値は `annotate` と同じ。

    BERT の読み列は momo の書式そのもの（漢数字は数字、助詞は ワ・エ）なので、
    ブロックごとに差し替えるだけでよい。マスあけは下書きのまま残す。
    """
    units = blocks_of(sentence)
    draft, spaces = parse_segment(segment)
    fixed, _ = parse_segment(corrected)
    if not len(draft) == len(fixed) == len(units):
        return segment, ["momoの下書きとブロック数が合わない"]

    flags: list[str] = []
    k = 0
    while k < len(units):
        if draft[k] == fixed[k]:
            k += 1
            continue
        # 続けて食い違うブロックは1語として報告する。マスあけはまたがない
        end = k + 1
        while end < len(units) and draft[end] != fixed[end] and end not in spaces:
            end += 1
        surface = "".join(blk for _, blk in units[k:end])
        flags.append(
            f"読み分けの食い違い:{surface} momo={'/'.join(draft[k:end])}/BERT={'/'.join(fixed[k:end])}"
        )
        k = end
    return render(fixed, spaces), flags


# --- tenji の読みで直す ---------------------------------------------------

# 実行環境（WASM とモデル）の既定の場所。環境変数 TENJI_RUNTIME で変えられる
TENJI_RUNTIME = r"D:\ThirdParty\tenji\nvda\addon\globalPlugins\tenjiJP\runtime"


def run_tenji(sentences: list[str], runtime: str) -> list[dict]:
    """文の並びを tenji にまとめて渡し、文ごとの結果を返す（`tenji_batch.cjs`）。"""
    node = shutil.which("node")
    if not node:
        sys.exit("--tenji には node.js が要る")
    if not os.path.isfile(os.path.join(runtime, "tenji_wasm_wrapper.cjs")):
        sys.exit(f"tenji の実行環境が見つからない: {runtime}（--tenji-runtime で指定する）")
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tenji_batch.cjs")
    done = subprocess.run(
        [node, script, runtime],
        input="".join(json.dumps(s, ensure_ascii=False) + "\n" for s in sentences),
        capture_output=True,
        encoding="utf-8",
    )
    if done.returncode:
        sys.exit(f"tenji を動かせなかった:\n{done.stderr}")
    results = [json.loads(line) for line in done.stdout.splitlines()]
    if len(results) != len(sentences):
        sys.exit(f"tenji の結果が {len(results)} 件で、文の数 {len(sentences)} と合わない")
    return results


def known_reading(unit: str, reading: str, dic: dict[str, list[str]]) -> bool:
    return any(reading in reading_variants(c) for c in dic.get(unit, ()))


def settle_run(
    run: list[str], readings: list[str], dic: dict[str, list[str]]
) -> list[str]:
    """漢字の続きの中で、読みの区切りだけがずれた所を辞書の候補で配り直す。

    tenji は 学校 を ガッコ/ー、屡々 を シバシ/バ と割ることがある。
    """
    fixed = list(readings)
    for k in range(1, len(run)):
        both = fixed[k - 1] + fixed[k]
        half = both[: len(both) // 2]
        if run[k] == "々" and both[len(half) :] in reading_variants(half):
            fixed[k - 1 : k + 1] = [half, both[len(half) :]]
    if "々" in run:
        return fixed  # 辞書では配れない
    strange = sum(
        r[:1] in NOT_AT_HEAD or not known_reading(u, r, dic) for u, r in zip(run, fixed)
    )
    if strange:
        picked, free, _ = best_split(run, "".join(fixed), dic)
        if picked and free < strange:
            return list(picked)
    return fixed


def annotate_tenji(
    sentence: str, segment: str, result: dict, tokenizer, dic: dict[str, list[str]]
) -> tuple[str, list[str]]:
    """tenji の読みで下書きを直す。返り値は `annotate` と同じ。

    漢数字を含む語とマスあけは momo の下書きを残す。Sudachi の読みは採らず、
    食い違った語に印を付けるのに使う。
    """
    units = [blk for _, blk in blocks_of(sentence)]
    draft, spaces = parse_segment(segment)
    if len(draft) != len(units):
        return segment, ["momoの下書きとブロック数が合わない"]
    if "error" in result:
        return segment, [f"tenjiで変換できない:{result['error']}"]

    # Sudachi の読み。配れなかったブロックは空のまま残る
    blank = render([""] * len(units), spaces)
    checked, _ = parse_segment(annotate(sentence, blank, tokenizer, dic)[0])

    index = {pos: k for k, (pos, _) in enumerate(blocks_of(sentence))}
    index[len(sentence)] = len(units)
    groups: list[list] = []  # [最初のブロック, 終わり, 読み]
    for start, end, kana in result["spans"]:
        while end not in index:
            end += 1  # 小書き仮名の手前で切れている
        if start in index:
            groups.append([index[start], index[end], to_katakana(kana)])
        else:
            groups[-1][2] += to_katakana(kana)

    readings = list(draft)
    flags: list[str] = []
    for k, end, kana in groups:
        blocks = units[k:end]
        if "".join(map(to_katakana, blocks)) == kana:
            # かなはそのまま返る。句読点や記号とひとまとまりのこともある
            for j in range(k, end):
                if is_readable(units[j]):
                    readings[j] = to_katakana(units[j])
            continue
        if any(b in KANSUJI or not is_readable(b) for b in blocks):
            continue
        # 動詞の語尾の う は長音にしない。tenji は 救う をスクー、言う をユー とする
        if blocks[-1] == "う" and kana.endswith("ー") and checked[end - 1] == "ウ":
            kana = kana[:-1] + "ウ"
        if blocks[0] == "言" and units[k + 1 : k + 2] == ["う"] and kana[0] == "ユ":
            kana = "イ" + kana[1:]
        if len(blocks) == 1:
            readings[k] = kana
            continue
        picked, _, _ = best_split(blocks, kana, dic)
        if picked is None:
            flags.append(f"分割不能:{''.join(blocks)}={kana}")
        else:
            readings[k:end] = picked

    k = 0
    while k < len(units):
        end = k
        while (
            end < len(units)
            and KANJI_OR_NOMA.match(units[end])
            and units[end] not in KANSUJI
            and (end == k or end not in spaces)
        ):
            end += 1
        if end - k > 1:
            readings[k:end] = settle_run(units[k:end], readings[k:end], dic)
        k = max(end, k + 1)

    at = 0
    for token in tokenizer.tokenize(sentence, SplitMode.A):
        surface = token.surface()
        start, at = at, at + len(surface)
        if start not in index or at not in index:
            continue
        span = range(index[start], index[at])
        if any(units[k] in KANSUJI for k in span):
            flags.append(f"漢数字:{surface}")
            continue
        if not all(is_readable(units[k]) for k in span):
            continue
        ours = [readings[k] for k in span]
        theirs = [checked[k] for k in span]
        if all(theirs) and ours != theirs:
            flags.append(
                f"読み分けの食い違い:{surface} tenji={'/'.join(ours)}/辞書={'/'.join(theirs)}"
            )
            continue
        kanji = [k for k in span if KANJI.match(units[k])]
        if any(units[k] not in dic for k in kanji):
            flags.append(f"未収録の字:{surface}={'/'.join(ours)}")
        elif not all(known_reading(units[k], readings[k], dic) for k in kanji):
            flags.append(f"新しい読み:{surface}={'/'.join(ours)}")
    return render(readings, spaces), flags


# --- 入口 -----------------------------------------------------------------


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, ".."))
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("sentences", help="1行1文のテキスト")
    ap.add_argument("out", help="出力するレビュー用の3行形式テキスト")
    ap.add_argument("--review", help="要確認の件だけを書き出す TSV")
    ap.add_argument(
        "--model",
        default="large",
        choices=list(BUNDLED_MODELS),
        help="同梱モデル（`momo --model` と同じ。small=w4, medium=large の枝刈り版, large=w7）",
    )
    ap.add_argument("--model-file", help="同梱モデルの代わりに使う .mbm / .mbmf")
    ap.add_argument(
        "--single-dict", help="予測器に渡す単一文字辞書（省略時はモデル同梱）"
    )
    ap.add_argument(
        "--dict",
        default=os.path.join(root, "dataset", "single_character_dic.tsv"),
        help="読みを配り直すときに参照する単一文字辞書",
    )
    ap.add_argument(
        "--raw",
        default=os.path.join(root, "dataset", "basic_raw.tsv"),
        help="漢字と読みのずれを点検するときに実績として数える注釈済みデータ",
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument(
        "--bert",
        action="store_true",
        help="Sudachi の代わりに BERT 読みモードで直す（$MOMO_DATASET_DIR/momo-bert を読む）",
    )
    source.add_argument(
        "--tenji",
        action="store_true",
        help="google/tenji の読みで直し、Sudachi と食い違う語に印を付ける（node.js が要る）",
    )
    ap.add_argument(
        "--tenji-runtime",
        default=os.environ.get("TENJI_RUNTIME", TENJI_RUNTIME),
        help="tenji の WASM とモデルを置いたディレクトリ（既定は環境変数 TENJI_RUNTIME）",
    )
    args = ap.parse_args()

    with io.open(args.sentences, encoding="utf-8") as f:
        sentences = [l.strip() for l in f if l.strip()]
    predictor = build_predictor(args.model, args.model_file, args.single_dict)
    translator = momors_py.BrailleTranslator()
    counts = load_reading_counts(args.raw)
    if args.bert:
        bert = build_predictor(
            args.model, args.model_file, args.single_dict, bert=bert_dir()
        )

        def fix(sentence: str, before: str) -> tuple[str, list[str]]:
            return annotate_bert(sentence, before, bert.predict(sentence).segmented)

    else:
        dic = load_single_char_dict(args.dict)
        tokenizer = Dictionary(dict="full").tokenizer(mode=SplitMode.A)

        if args.tenji:
            results = dict(zip(sentences, run_tenji(sentences, args.tenji_runtime)))

            def fix(sentence: str, before: str) -> tuple[str, list[str]]:
                return annotate_tenji(
                    sentence, before, results[sentence], tokenizer, dic
                )

        else:

            def fix(sentence: str, before: str) -> tuple[str, list[str]]:
                return annotate(sentence, before, tokenizer, dic)

    records, review, tally = [], [], Counter()
    for sentence in sentences:
        before = predictor.predict(sentence).segmented
        after, flags = fix(sentence, before)
        flags += check_alignment(sentence, after, counts)
        # 点訳器はかなを受け取るので、直したあとの読み列を渡す。
        braille = translator.translate_japanese(to_kana(after)).braille
        records.append((sentence, before, braille, after))
        tally["要確認の件" if flags else "そのまま使える件"] += 1
        tally["読みが直った件" if after != before else "読みは変わらない件"] += 1
        for f in flags:
            tally[f.split(":")[0]] += 1
        if flags:
            review.append((sentence, "、".join(flags)))

    with io.open(args.out, "w", encoding="utf-8") as f:
        for src, before, braille, after in records:
            f.write(f"{src}\n{before}\n{braille}\n{after}\n\n")
    if args.review:
        with io.open(args.review, "w", encoding="utf-8") as f:
            for src, why in review:
                f.write(f"{src}\t{why}\n")

    print(f"{len(records)} 件を {args.out} に書いた")
    for k, v in tally.most_common():
        print(f"  {k:24s}{v:>5}")


if __name__ == "__main__":
    main()
