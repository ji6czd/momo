"""アクセントのマスター（accent_basic_raw.tsv）を点検し、まだ無い文の下書きを後ろに足す。

    task accent:draft

dataset/accent_basic_raw.tsv は「原文 TAB アクセント」で、手で直してよい。仮名は braille_basic_raw.tsv の注釈のままで、
`'` は下がる所、`|` は句の切れ目、`、。？` は休止。`[ ]` で囲んだ所は学習に使わない（下書きでは、
Mecari の読みが注釈と合わなかった所）。

今ある行は書き換えない。braille_basic_raw.tsv の読みを直して合わなくなった行は、行番号を表示する。手で直すか、
--redo を付けて、合わない行だけ下書きを作り直す。
"""

import argparse
from difflib import SequenceMatcher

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
            after[start + nucleus - 1] = "'"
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


def draft(data: list[tuple[str, list[Word]]], mecari: str) -> list[str]:
    """Mecari の下書き。"""
    texts = [text for text, _ in data]
    drafts = [align(words, g) for (_, words), g in zip(data, lib.mecari(texts, mecari))]
    used = sum(e - s for d in drafts for s, e in d)
    total = sum(len(w.moras) for _, words in data for w in words)
    print(f"下書き {len(data)} 文、使える拍 {used / max(total, 1):.1%}")
    return [render(words, d) for (_, words), d in zip(data, drafts)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mecari", default="D:/ThirdParty/mecari-runtime")
    ap.add_argument("--redo", action="store_true", help="注釈と合わない行の下書きを作り直す")
    args = ap.parse_args()

    master = momo_data.ACCENTS
    accents = momo_data.load_accents()
    data = momo_data.load()
    new, wrong = [], []
    for text, words in data:
        if text not in accents:
            new.append((text, words))
            continue
        number, accent = accents[text]
        try:
            momo_data.read_accent(words, accent)
        except ValueError as e:
            wrong.append((text, words))
            print(f"{number} 行目 {e}")
    for text in accents.keys() - {text for text, _ in data}:
        print(f"{accents[text][0]} 行目 braille_basic_raw.tsv に無い文です（学習には使わない）")
    print(f"{master.name} {len(accents)} 文：注釈と合わない行 {len(wrong)}、まだ無い文 {len(new)}")

    todo = new + (wrong if args.redo else [])
    if not todo:
        return
    # 注釈から作った拍の並び（休止を含む）が、読み上げのときと同じ形かを確かめる。
    guesses = momo_data.predict([text for text, _ in data])
    same = sum(words == guess for (_, words), guess in zip(data, guesses)) / len(data)
    print(f"momo の推定と全く同じ文 {same:.1%}")
    if same < 0.98:
        raise SystemExit("注釈の読み取り方が、推論とずれています")
    lines = master.read_text(encoding="utf-8").splitlines()
    for (text, _), accent in zip(todo, draft(todo, args.mecari)):
        if text in accents:
            lines[accents[text][0] - 1] = f"{text}\t{accent}"
        else:
            lines.append(f"{text}\t{accent}")
    master.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"足した文 {len(new)}、作り直した行 {len(todo) - len(new)}")


if __name__ == "__main__":
    main()
