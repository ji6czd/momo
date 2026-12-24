"""補. dataset/mining_pool.tsv の誤りを連濁の過不足などの型に分類して表示する。"""

import io, collections
from _paths import *

pool = [
    l.rstrip("\n").split("\t")
    for l in io.open(DATASET + r"\mining_pool.tsv", encoding="utf-8")
]
V = dict(
    zip(
        "カキクケコサシスセソタチツテトハヒフヘホ",
        "ガギグゲゴザジズゼゾダヂヅデドバビブベボ",
    )
)
H = dict(zip("ハヒフヘホ", "パピプペポ"))
UV = {v: k for k, v in V.items()}
UH = {v: k for k, v in H.items()}
c = collections.Counter()
ex = collections.defaultdict(list)
for surf, exp, got, pos, src in pool:
    if len(exp) == len(got):
        d = [i for i in range(len(exp)) if exp[i] != got[i]]
        if len(d) == 1:
            i = d[0]
            a, b = got[i], exp[i]
            if surf[:1] == "は" and i == 0 and a == "ワ" and b == "ハ":
                c["語頭のはを助詞ワと誤読"] += 1
                ex["語頭のはを助詞ワと誤読"].append(surf)
                continue
            if surf[:1] == "へ" and i == 0 and a == "エ" and b == "ヘ":
                c["語頭のへを助詞エと誤読"] += 1
                ex["語頭のへを助詞エと誤読"].append(surf)
                continue
            if V.get(a) == b or H.get(a) == b:
                c["連濁・半濁が不足"] += 1
                ex["連濁・半濁が不足"].append(surf)
                continue
            if UV.get(a) == b or UH.get(a) == b:
                c["連濁・半濁の過剰"] += 1
                ex["連濁・半濁の過剰"].append(surf)
                continue
            c["1文字差のその他"] += 1
            ex["1文字差のその他"].append(surf)
            continue
    c["2文字以上の差"] += 1
tot = len(pool)
for k, v in c.most_common():
    print(f"  {k:22s}{v:>7,}  ({v / tot * 100:4.1f}%)  例: {'、'.join(ex[k][:5])}")
print(f"  {'合計':22s}{tot:>7,}")
