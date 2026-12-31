"""basic_raw.tsv の文に、アクセントの下書きを付ける。

    uv run --project momo-train --with "pyopenjtalk-plus[onnxruntime]" python tools/accent/02_draft.py

dataset/accent_draft.tsv に「原文 TAB Mecari の下書き TAB OpenJTalk の下書き」を書く。仮名は basic_raw の
注釈のままで、`↓` は下がる所、`|` は句の切れ目、`、。？` は休止。下書きの読みが注釈と合わない所は
`[ ]` で囲む（学習には使わない）。何度でも作り直せるので、手では直さない。
"""

import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import accent_lib as lib
import momo_data
from momo_data import BREATH, Word


def align(words: list[Word], guess: list[lib.Phrase]) -> dict[tuple[int, int], int]:
    """下書きのうち、読みが注釈と合う句だけ。(始まり, 終わり) → 下がる拍。位置は注釈の拍。"""
    ours = lib.unify([m for w in words for m in w.moras])
    theirs = lib.moras_of(guess)
    place = {}
    for a, b, n in SequenceMatcher(None, ours, theirs, autojunk=False).get_matching_blocks():
        place.update((b + i, a + i) for i in range(n))
    breaths, at = set(), 0
    for w in words:
        at += len(w.moras)
        if w.pause in BREATH:
            breaths.add(at)
    out = {}
    for (start, end), nucleus in lib.spans(guess).items():
        first, last = place.get(start), place.get(end - 1)
        if (
            first is not None
            and last == first + end - start - 1
            and all(place.get(i) == first + i - start for i in range(start, end))
            and not breaths & set(range(first + 1, last + 1))
        ):
            out[first, last + 1] = nucleus
    return out


def render(words: list[Word], phrases: dict[tuple[int, int], int]) -> str:
    moras = [m for w in words for m in w.moras]
    before, after = [""] * len(moras), [""] * len(moras)
    known = [False] * len(moras)
    cuts = set()
    for (start, end), nucleus in phrases.items():
        known[start:end] = [True] * (end - start)
        cuts |= {start, end}
        if nucleus:
            after[start + nucleus - 1] = "↓"
    marks, at = {}, 0
    for w in words:
        at += len(w.moras)
        if w.pause in BREATH:
            marks[at] = {"Sentence": "。", "Question": "？"}.get(w.pause, "、")
    for i in range(len(moras)):
        if not known[i]:
            if i == 0 or known[i - 1] or i in marks:
                before[i] = "["
            if i + 1 == len(moras) or known[i + 1] or i + 1 in marks:
                after[i] = "]"
        if i + 1 in marks:
            after[i] += marks[i + 1]
        elif i + 1 in cuts and i + 1 < len(moras):
            after[i] += "|"
    return "".join(b + m + a for b, m, a in zip(before, moras, after))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mecari", default="D:/ThirdParty/mecari-runtime")
    ap.add_argument("--out", type=Path, default=momo_data.ROOT / "dataset/accent_draft.tsv")
    args = ap.parse_args()

    data = momo_data.load()
    texts = [text for text, _ in data]
    # 注釈から作った拍の並び（休止を含む）が、読み上げのときと同じ形かを確かめる。
    same = sum(words == guess for (_, words), guess in zip(data, momo_data.predict(texts)))
    print(f"momo の推定と全く同じ文 {same / len(data):.1%}")
    if same < 0.98 * len(data):
        raise SystemExit("注釈の読み取り方が、推論とずれています")
    total = sum(len(w.moras) for _, words in data for w in words)
    print(f"{len(data)} 文、{total} 拍")
    drafts = {}
    for name, guesses in (
        ("Mecari", lib.mecari(texts, args.mecari)),
        ("OpenJTalk", lib.openjtalk(texts)),
    ):
        drafts[name] = [align(words, g) for (_, words), g in zip(data, guesses)]
        covered = [sum(e - s for s, e in d) for d in drafts[name]]
        sizes = [sum(len(w.moras) for w in words) for _, words in data]
        full = sum(c == n for c, n in zip(covered, sizes))
        print(
            f"{name}: 使える句 {sum(map(len, drafts[name]))}、"
            f"拍の {100 * sum(covered) / total:.1f}%、全部使える文 {full}"
        )

    tally = Counter()
    for a, b in zip(drafts["Mecari"], drafts["OpenJTalk"]):
        same = a.keys() & b.keys()
        tally["Mecari の句"] += len(a)
        tally["切れ目が一致"] += len(same)
        tally["アクセントも一致"] += sum(a[k] == b[k] for k in same)
    print("2つの一致: " + "、".join(f"{k} {v}" for k, v in tally.items()))

    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("#原文\tMecari\tOpenJTalk\n")
        for i, (text, words) in enumerate(data):
            f.write("\t".join([text, *(render(words, d[i]) for d in drafts.values())]) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
