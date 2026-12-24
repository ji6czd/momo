import io, re, collections, functools, sys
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
HANDAKU = dict(zip("ハヒフヘホ", "パピプペポ"))


def variants(c):
    out = {c}
    if c and c[0] in VOICE:
        out.add(VOICE[c[0]] + c[1:])
    if c and c[0] in HANDAKU:
        out.add(HANDAKU[c[0]] + c[1:])
    if len(c) > 1 and c[-1] in "クキチツ":
        out.add(c[:-1] + "ッ")
    return out


H2K = lambda s: "".join(chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch for ch in s)


def alignable(surf, read):
    n = len(surf)
    memo = {}

    def go(i, j):
        if i == n:
            return j == len(read)
        if (i, j) in memo:
            return memo[(i, j)]
        ch = surf[i]
        ok = False
        k = H2K(ch)
        if "ァ" <= k <= "ヶ" or k == "ー":
            if read.startswith(k, j):
                ok = go(i + 1, j + 1)
            if not ok and k in "ウイ" and read.startswith("ー", j):
                ok = go(i + 1, j + 1)
        else:
            for cand in dic.get(ch, ()):
                for v in variants(cand):
                    if read.startswith(v, j) and go(i + 1, j + len(v)):
                        ok = True
                        break
                if ok:
                    break
        memo[(i, j)] = ok
        return ok

    return go(0, 0)


# attestation from basic_data.tsv
att = collections.Counter()
for line in io.open(ROOT + r"\dataset\basic_data.tsv", encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    if len(p) < 2 or p[0].startswith("#"):
        continue
    if p[1] in ("_", "続", ""):
        continue
    att[(p[0], p[1])] += 1
print("attested (char,reading) pairs:", len(att))

rows = [
    l.rstrip("\n").split("\t") for l in io.open(SP + r"\miss.tsv", encoding="utf-8")
]
print("misses:", len(rows))
c = collections.Counter()
no_dic = []
yes = []
for cost, surf, exp, pred, p1, p2, st in rows:
    missing = [
        ch
        for ch in surf
        if not ("ぁ" <= ch <= "ゖ" or "ァ" <= ch <= "ヶ" or ch == "ー")
        and ch not in dic
    ]
    if missing:
        c["辞書に文字自体が無い"] += 1
        no_dic.append((cost, surf, exp, "".join(missing)))
        continue
    if alignable(surf, exp):
        c["候補内で構成可(=モデル選択ミス)"] += 1
        yes.append((int(cost), surf, exp, pred, p1, p2, st))
    else:
        c["候補に読みが無い(辞書拡張要)"] += 1
        no_dic.append((cost, surf, exp, "-"))
for k, v in c.items():
    print(f"  {k:28s}{v:>7,}")


# novelty score for the model-fixable set
def novelty(surf, read):
    # best-effort: count chars whose candidate reading used is rare/unseen
    return sum(
        1 for ch in surf if not any(att.get((ch, r), 0) > 0 for r in dic.get(ch, ()))
    )


scored = []
for cost, surf, exp, pred, p1, p2, st in yes:
    unseen = sum(
        1 for ch in surf if ch in dic and not any((ch, r) in att for r in dic[ch])
    )
    scored.append((unseen, cost, surf, exp, pred, st))
d = collections.Counter(s[0] for s in scored)
print(
    "\n未出現漢字(=basic_rawに一度も読みが現れない字)を含む数の分布:", sorted(d.items())
)
io.open(SP + r"\fixable.tsv", "w", encoding="utf-8").write(
    "".join(f"{a}\t{b}\t{c_}\t{d_}\t{e}\t{f}\n" for a, b, c_, d_, e, f in scored)
)
io.open(SP + r"\dictgap.tsv", "w", encoding="utf-8").write(
    "".join("\t".join(map(str, r)) + "\n" for r in no_dic)
)
print("\n--- モデル選択ミス 例 25 ---")
for s in scored[:25]:
    print("  ", s[2], "期待=", s[3], "予測=", s[4])
print("\n--- 辞書拡張が要る 例 25 ---")
for r in no_dic[:25]:
    print("  ", r[1], "期待=", r[2], "欠字=", r[3])
