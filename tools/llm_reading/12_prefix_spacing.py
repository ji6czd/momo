"""一字の接頭語の後のあけ・続けの注釈を、braille_basic_raw.tsv から一覧にする。

点字の分かち書きでは、接頭語の後をあけるか続けるかが拍数で決まる（方角は接頭語の拍数で
東 日本／西日本、「本」は後ろの語の拍数で 本 研究／本校）。注釈の揺れを見つけて揃えるための一覧。

    uv run python 12_prefix_spacing.py [--raw ../../dataset/braille_basic_raw.tsv] [--out ../../dataset/prefix_spacing_lines.tsv]

対象は 全・超・非・急・旧・他・本 と、方角（東西南北）＋日本・半球。語の頭にあって、後ろに
漢字が 2 字以上続く所だけを載せる（全身 運動・本格的は載り、全体の・本当は載らない）。

列: prefix kind line split annotation context
- kind: 接頭語の直後にあきがあれば あけ、なければ 続け
- line: braille_basic_raw.tsv の実際の行番号（空行・# 行も数える）
- split: 原文の SHA-256 を 10 で割った余りが 0 なら dev（01_split.py と同じ規則）
- annotation: あけなら 接頭語＋あき＋次の漢字の並び、続けなら あきまでの漢字の並び
- context: 分かち書きした原文の前後
"""

import argparse
import hashlib
import os

from _common import DATASET, RAW_PATH, parse_gold, read_raw_numbered

PREFIXES = "全超非急旧他本"
DIRECTIONS = "東西南北"
DIR_TAILS = ("日本", "半球")
OUT_PATH = os.path.join(DATASET, "prefix_spacing_lines.tsv")


def is_kanji(ch: str) -> bool:
    return "一" <= ch <= "鿿" or ch == "々"


def is_word_char(ch: str) -> bool:
    # 中黒（・）などの記号は語の文字に数えない
    return (
        is_kanji(ch)
        or "ぁ" <= ch <= "ゖ"
        or "ァ" <= ch <= "ヺ"
        or ch == "ー"
        or ch.isalnum()
    )


def kanji_run_len(seg: str, i: int) -> int:
    """i から始まる漢字の並び（あきをまたぐ）の字数。"""
    n = 0
    k = i
    while k < len(seg):
        if is_kanji(seg[k]):
            n += 1
        elif not (seg[k] == " " and k + 1 < len(seg) and is_kanji(seg[k + 1])):
            break
        k += 1
    return n


def is_dev(text: str) -> bool:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % 10 == 0


def collect(raw_path: str) -> list[tuple[str, str, int, str, str, str]]:
    rows = []
    for line_num, line in read_raw_numbered(raw_path):
        g = parse_gold(line, line_num)
        seg = "".join(s.surface + (" " if s.space_after else "") for s in g.slots)
        split = "dev" if is_dev(g.text) else "train"
        for i, ch in enumerate(seg):
            if i > 0 and seg[i - 1] != " " and is_word_char(seg[i - 1]):
                continue  # 語の頭でない
            spaced = seg[i + 1 : i + 2] == " "
            j = i + 2 if spaced else i + 1
            if j >= len(seg) or not is_kanji(seg[j]):
                continue
            # 接頭語の後に漢字が 2 字以上続く所だけ（あけるか続けるかが問題になる所）
            if kanji_run_len(seg, i) < 3:
                continue
            end = seg.find(" ", j)
            end = len(seg) if end < 0 else end
            if ch in PREFIXES:
                prefix = ch
            elif ch in DIRECTIONS and any(seg.startswith(t, j) for t in DIR_TAILS):
                tail = next(t for t in DIR_TAILS if seg.startswith(t, j))
                prefix = "方角＋" + tail
                end = j + len(tail)
            else:
                continue
            # 語末の仮名は含めず、漢字の並びまでで切る
            k = j
            while k < end and is_kanji(seg[k]):
                k += 1
            kind = "あけ" if spaced else "続け"
            context = seg[max(0, i - 11) : i + 14]
            rows.append((prefix, kind, line_num, split, seg[i:k], context))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default=RAW_PATH, help="braille_basic_raw.tsv 形式の入力")
    ap.add_argument("--out", default=OUT_PATH, help="一覧の出力先")
    args = ap.parse_args()

    rows = collect(args.raw)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("prefix\tkind\tline\tsplit\tannotation\tcontext\n")
        f.writelines("\t".join(str(x) for x in r) + "\n" for r in rows)

    counts: dict[tuple[str, str], int] = {}
    for prefix, kind, *_ in rows:
        counts[(prefix, kind)] = counts.get((prefix, kind), 0) + 1
    for prefix in sorted({p for p, _ in counts}):
        print(
            f"{prefix}\tあけ {counts.get((prefix, 'あけ'), 0)}"
            f"\t続け {counts.get((prefix, '続け'), 0)}"
        )
    print(f"{len(rows)} 行 → {args.out}")


if __name__ == "__main__":
    main()
