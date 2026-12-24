"""語の読みを1文字ずつに配る部品。07 が使う。

    from _solver import dic, solve, KJ

`dic` は single_character_dic.tsv（漢字 → 読み候補）。`solve(surf, read)` は
読み `read` を `surf` の各文字に配り、辞書に無い読みを当てた数が最少の解を
(n_free, [(文字, 読み, 辞書に無いか)]) で返す。解が無ければ (99, None)。
"""

import io, re
from _paths import *

dic = {}
for line in io.open(DATASET + r"\single_character_dic.tsv", encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 2 and p[0]:
        dic[p[0]] = [x for x in p[1:] if x]
V = dict(
    zip(
        "カキクケコサシスセソタチツテトハヒフヘホ",
        "ガギグゲゴザジズゼゾダヂヅデドバビブベボ",
    )
)
H = dict(zip("ハヒフヘホ", "パピプペポ"))


def variants(c):
    """連濁・半濁・促音便で姿を変えた読みを列挙する。"""
    o = {c}
    if c and c[0] in V:
        o.add(V[c[0]] + c[1:])
    if c and c[0] in H:
        o.add(H[c[0]] + c[1:])
    if len(c) > 1 and c[-1] in "クキチツ":
        o.add(c[:-1] + "ッ")
    return sorted(o)


H2K = lambda s: "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in s)
SMALL = set("ャュョァィゥェォヮーッ")


def mora_ends(r, j, maxm=4):
    """r[j:] を 1〜maxm モーラ取ったときの終端位置。"""
    out = []
    k = j
    m = 0
    while k < len(r) and m < maxm:
        k += 1
        while k < len(r) and r[k] in SMALL:
            k += 1
        m += 1
        out.append(k)
    return out


KJ = re.compile(r"[㐀-鿿豈-﫿]")


def solve(surf, read):
    """読みを文字に配る。辞書に無い読みを当てた数が最少の解を返す。"""
    n = len(surf)
    INF = (99, None)
    memo = {}

    def go(i, j):
        if i == n:
            return (0, []) if j == len(read) else INF
        if (i, j) in memo:
            return memo[(i, j)]
        ch = surf[i]
        k = H2K(ch)
        best = INF
        if not KJ.match(ch):
            if read.startswith(k, j):
                r = go(i + 1, j + 1)
                if r[0] < best[0]:
                    best = (r[0], [(ch, k, False)] + r[1])
            if k in "ウイ" and read.startswith("ー", j):
                r = go(i + 1, j + 1)
                if r[0] < best[0]:
                    best = (r[0], [(ch, "ー", False)] + r[1])
        else:
            for cand in dic.get(ch, ()):
                for v in variants(cand):
                    if read.startswith(v, j):
                        r = go(i + 1, j + len(v))
                        if r[0] < best[0]:
                            best = (r[0], [(ch, v, False)] + r[1])
            for e in mora_ends(read, j):
                r = go(i + 1, e)
                if r[0] + 1 < best[0]:
                    best = (r[0] + 1, [(ch, read[j:e], True)] + r[1])
        memo[(i, j)] = best
        return best

    return go(0, 0)
