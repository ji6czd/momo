"""続けて書いたカタカナの複合語のうち、momo のマスあけが怪しいものを一覧にする。

    .venv/Scripts/python 18_katakana_compounds.py ../samples ../eval/cc100_1k.txt

「バッソコンティヌオ」は「バッソ コンティヌオ」と書くが、「・」が無いとどこで切るかは字面から
決まらない。文章から6字以上続くカタカナを拾い、切れ目の提案と momo の結果を比べて、違うものを
dataset/mining_katakana.tsv に書く。文章から拾うのは語だけで、例文は新しく書く。

切れ目の提案は人が決めるための下書き。上から順に、当てはまったものを使う（「根拠」の列）。
  注釈  basic_raw.tsv にその語があれば、その注釈
  中黒  同じ文章に「・」で区切った形があれば、その位置
  辞書  Sudachi の短い単位と、basic_raw.tsv で切り離されている部品（ネット｜ワーク など）
中黒と辞書では、basic_raw.tsv の書き方に合わせて、2拍以下の部品は隣に続ける。

「違い」は large の結果を提案と比べたもの。上ほど先に見る。
  つながる・違う所で切れる  例文を書く候補
  余分に切れる              注釈と違う所か、2拍以下の部品を切り離している
  momoだけが切る            ワーク｜ショップ など。提案のほうが足りないことが多い
  小さいモデルだけ          large は提案と同じで、medium か small が違う
「回数」には「・」で区切った形も数える。

「決定」の列に、切る所を ｜ で書く（切らないならそのままの語）。作り直しても「決定」は残る。
「・」で区切った語のうち、人名を含むものは続けて書かれないので拾わない。
"""

import argparse
import importlib.util
import os
import re
import sys
from collections import Counter
from itertools import accumulate

import momors_py
from _paths import DATASET, SCRIPT_DIR
from sudachipy import Dictionary, SplitMode

_spec = importlib.util.spec_from_file_location(
    "overlap_check", os.path.join(SCRIPT_DIR, "17_overlap_check.py")
)
overlap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(overlap)

RAW = os.path.join(DATASET, "basic_raw.tsv")
OUT = os.path.join(DATASET, "mining_katakana.tsv")
MODELS = {
    "large": "basic_data_7.mbm",
    "medium": "basic_data_7_compact.mbm",
    "small": "basic_data_4.mbm",
}
CUT = "｜"
MIN_CHARS = 6
MIN_MORAS = 3  # これより短い部品は切り離さない
CONTEXT = 12  # 例に付ける前後の文字数
KATAKANA = re.compile(rf"[ァ-ヺー]{{{MIN_CHARS},}}")
DOTTED = re.compile(r"[ァ-ヺー]+(?:・[ァ-ヺー]+)+")
SMALL_KANA = re.compile(r"[ァィゥェォャュョヮ]")
HEADER = (
    "決定\t提案\t回数\tlarge\tmedium\tsmall\t違い\t根拠\t学習データの回数\t例\t場所"
)
BEFORE, AFTER = "先生は", "について話した。"

KINDS = ["つながる", "違う所で切れる", "余分に切れる", "momoだけが切る", "小さいモデルだけ"]

tokenizer = Dictionary(dict="full").tokenizer()


def moras(text: str) -> int:
    return len(SMALL_KANA.sub("", text))


def join_short(parts: list[str]) -> list[str]:
    """2拍以下の部品を、前（先頭なら後ろ）の部品に続ける。"""
    out: list[str] = []
    for part in parts:
        if out and (moras(part) < MIN_MORAS or moras(out[-1]) < MIN_MORAS):
            out[-1] += part
        else:
            out.append(part)
    return out


def annotated() -> tuple[dict[str, str], Counter, set[str]]:
    """basic_raw.tsv から、{語: 注釈の切れ目}・語の回数・切り離されている部品。"""
    cuts: dict[str, Counter] = {}
    counts: Counter = Counter()
    pieces: set[str] = set()
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(cols) < 2:
                continue
            kana = cols[1].replace("/ /", CUT).replace("/", "")
            for word in KATAKANA.findall(cols[0]):
                counts[word] += 1
                found = re.search((CUT + "?").join(map(re.escape, word)), kana)
                if found:
                    cuts.setdefault(word, Counter())[found.group()] += 1
                    if CUT in found.group():
                        pieces.update(found.group().split(CUT))
    best = {word: c.most_common(1)[0][0] for word, c in cuts.items()}
    return best, counts, {p for p in pieces if moras(p) >= MIN_MORAS}


def split_known(unit: str, pieces: set[str]) -> list[str]:
    """Sudachi が分けない単位を、知っている部品2つに割れるなら割る。"""
    for i in range(2, len(unit) - 1):
        if unit[:i] in pieces and unit[i:] in pieces:
            return [unit[:i], unit[i:]]
    return [unit]


def by_dictionary(words: list[str], pieces: set[str]) -> str:
    units = [m.surface() for w in words for m in tokenizer.tokenize(w, SplitMode.A)]
    return CUT.join(join_short([p for u in units for p in split_known(u, pieces)]))


def has_person(parts: list[str]) -> bool:
    return any(
        "人名" in m.part_of_speech()
        for part in parts
        for m in tokenizer.tokenize(part, SplitMode.C)
    )


def collect(paths: list[str]):
    """文章 -> (語の回数, {語: (例, 場所)}, {語: 「・」で区切った形})。"""
    counts: Counter = Counter()
    examples: dict[str, tuple[str, str]] = {}
    dotted: dict[str, str] = {}
    for path in overlap.corpus_files(paths):
        for sentence, place in overlap.corpus_sentences(path):
            spans = [(m.start(), m.end(), m.group()) for m in DOTTED.finditer(sentence)]
            found = []
            for a, b, text in spans:
                parts = text.split("・")
                word = "".join(parts)
                # 長い並びは語でなく列挙（ハイドン・モーツァルト・…）
                if len(word) >= MIN_CHARS and len(parts) == 2 and not has_person(parts):
                    dotted.setdefault(word, text)
                    found.append((a, b, word))
            for m in KATAKANA.finditer(sentence):
                if not any(a <= m.start() < b for a, b, _ in spans):
                    found.append((m.start(), m.end(), m.group()))
            for a, b, word in found:
                counts[word] += 1
                if word not in examples:
                    example = f"{sentence[max(0, a - CONTEXT) : a]}【{sentence[a:b]}】{sentence[b : b + CONTEXT]}"
                    examples[word] = (example.replace("\t", " "), place)
    return counts, examples, dotted


def predicted(predictor, word: str) -> str:
    kana = predictor.predict(BEFORE + word + AFTER).kana
    found = re.search(" ?".join(map(re.escape, word)), kana)
    if not found:
        sys.exit(f"カタカナの読みが字面と違う: {word} -> {kana}")
    return found.group().replace(" ", CUT)


def cut_points(text: str) -> set[int]:
    return set(accumulate(len(p) for p in text.split(CUT)[:-1]))


def difference(proposal: str, result: str, reason: str) -> str:
    if proposal == result:
        return ""
    want, got = cut_points(proposal), cut_points(result)
    if want - got and got - want:
        return "違う所で切れる"
    if want - got:
        return "つながる"
    if reason == "注釈" or any(moras(p) < MIN_MORAS for p in result.split(CUT)):
        return "余分に切れる"
    return "momoだけが切る"


def old_decisions() -> dict[str, str]:
    """前に書き込んだ「決定」。{語: 決定}"""
    if not os.path.exists(OUT):
        return {}
    out = {}
    with open(OUT, encoding="utf-8-sig") as f:
        if next(f).rstrip("\n") != HEADER:
            sys.exit(f"列が違うので、決定を引き継げない: {OUT}")
        for line in f:
            decision, proposal = line.rstrip("\n").split("\t")[:2]
            if decision:
                out[proposal.replace(CUT, "")] = decision
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="続けて書いたカタカナの複合語で、momo のマスあけが怪しいものを拾う"
    )
    parser.add_argument("texts", nargs="+", help="文章のファイルかフォルダ")
    args = parser.parse_args()

    decisions = old_decisions()
    cuts, trained, pieces = annotated()
    counts, examples, dotted = collect(args.texts)
    predictors = [
        momors_py.Predictor(os.path.join(DATASET, name)) for name in MODELS.values()
    ]

    rows = []
    kinds: Counter = Counter()
    for word, count in counts.items():
        if word in cuts:
            proposal, reason = cuts[word], "注釈"
        elif word in dotted:
            proposal, reason = by_dictionary(dotted[word].split("・"), pieces), "中黒"
        else:
            proposal, reason = by_dictionary([word], pieces), "辞書"
        results = [predicted(p, word) for p in predictors]
        differences = [difference(proposal, r, reason) for r in results]
        if not any(differences) and word not in decisions:
            continue
        # 違いは large を先に見て、large が合っていれば小さいモデルのもの
        kind = differences[0] or "小さいモデルだけ"
        kinds[kind] += 1
        example, place = examples[word]
        rows.append(
            (KINDS.index(kind), -count, word)
            + ("\t".join([decisions.pop(word, ""), proposal, str(count), *results, kind, reason,
                          str(trained[word]), example, place]),)
        )  # fmt: skip
    if decisions:
        sys.exit(f"今の文章に出てこない語の決定が消えるので止めた: {'、'.join(decisions)}")
    rows.sort()
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n")
        f.writelines(row[-1] + "\n" for row in rows)

    print(f"カタカナ語 {len(counts):,}（のべ {sum(counts.values()):,}）")
    for kind in KINDS:
        print(f"  {kind}: {kinds[kind]:,}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
