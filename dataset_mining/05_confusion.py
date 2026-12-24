import io, re, collections
from _paths import *

dic = {}
for line in io.open(ROOT + r"\dataset\single_character_dic.tsv", encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    if len(p) >= 2 and p[0]:
        dic[p[0]] = [x for x in p[1:] if x]
VOICE = dict(
    zip(
        "カキクケコサシスセソタチツテトハヒフヘホ",
        "ガギグゲゴザジズゼゾダヂヅデドバビブベボ",
    )
)
HAND = dict(zip("ハヒフヘホ", "パピプペポ"))


def variants(c):
    o = {c}
    if c and c[0] in VOICE:
        o.add(VOICE[c[0]] + c[1:])
    if c and c[0] in HAND:
        o.add(HAND[c[0]] + c[1:])
    if len(c) > 1 and c[-1] in "クキチツ":
        o.add(c[:-1] + "ッ")
    return sorted(o)


H2K = lambda s: "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in s)


def align(surf, read):
    n = len(surf)
    memo = {}

    def go(i, j):
        if i == n:
            return [] if j == len(read) else None
        if (i, j) in memo:
            return memo[(i, j)]
        ch = surf[i]
        k = H2K(ch)
        res = None
        if "ァ" <= k <= "ヶ" or k == "ー":
            for t in [k, "ー"] if k in "ウイ" else [k]:
                if read.startswith(t, j):
                    r = go(i + 1, j + 1)
                    if r is not None:
                        res = [(ch, t)] + r
                        break
        else:
            for cand in dic.get(ch, ()):
                for v in variants(cand):
                    if read.startswith(v, j):
                        r = go(i + 1, j + len(v))
                        if r is not None:
                            res = [(ch, v)] + r
                            break
                if res:
                    break
        memo[(i, j)] = res
        return res

    return go(0, 0)


rows = [
    l.rstrip("\n").split("\t")
    for l in io.open(SP + r"\shortlist.tsv", encoding="utf-8")
]
print("対象(splitA/B・送り仮名変種なし):", len(rows))
conf = collections.Counter()
ex = collections.defaultdict(list)
nofit = 0
for c, surf, exp, pred in rows:
    a = align(surf, exp)
    b = align(surf, pred.replace(" ", ""))
    if a is None or b is None or len(a) != len(b):
        nofit += 1
        continue
    for (ch, re_), (ch2, rp) in zip(a, b):
        if re_ != rp and not ("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ"):
            conf[(ch, rp, re_)] += 1
            ex[(ch, rp, re_)].append(surf)
print("整列できず:", nofit)
print("異なり対立ペア数:", len(conf))
tot = sum(conf.values())
print("延べ誤り箇所:", tot)
cum = 0
for k, (pair, v) in enumerate(conf.most_common(), 1):
    cum += v
    if k in (50, 100, 200, 300, 500, 800, 1200, 2000):
        print(f"  上位{k:>4}対立で 延べ誤りの {cum / tot * 100:.1f}% をカバー")
print("\n--- 頻出の読み分け対立 上位40 ---")
for (ch, rp, re_), v in conf.most_common(40):
    print(f"  {v:>4} {ch}: 誤{rp} → 正{re_}\t例: {'、'.join(ex[(ch, rp, re_)][:4])}")
io.open(SP + r"\confusion.tsv", "w", encoding="utf-8").write(
    "".join(
        f"{v}\t{ch}\t{rp}\t{re_}\t{'、'.join(ex[(ch, rp, re_)][:8])}\n"
        for (ch, rp, re_), v in conf.most_common()
    )
)
