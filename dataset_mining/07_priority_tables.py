"""2. work/cand_norm.tsv の各語を momo で予測し、Sudachi の読みと突き合わせて
dataset/mining_pool.tsv・mining_confusion.tsv・mining_newreading.tsv を作る。"""

import io, collections
from _paths import *
from _solver import solve, KJ

O = set("オコソトノホモヨロヲゴゾドボポョ")
U = set("ウクスツヌフムユルグズヅブプュ")


def longify(r):
    out = []
    for ch in r:
        out.append(
            "ー" if (ch == "ウ" and out and (out[-1] in O or out[-1] in U)) else ch
        )
    return "".join(out)


corpus = "\n".join(
    l.split("\t")[0] for l in io.open(DATASET + r"\basic_raw.tsv", encoding="utf-8")
)
rows = [
    l.rstrip("\n").split("\t")
    for l in io.open(SP + r"\cand_norm.tsv", encoding="utf-8")
]
momo = predictor()
print(f"{len(rows):,} 語を予測中…", flush=True)
preds = [momo.predict(r[0]).kana for r in rows]
st = collections.Counter()
pool = []
for (surf, read, p1, p2, src), pred in zip(rows, preds):
    st["対象語"] += 1
    exp = longify(read)
    got = pred.replace(" ", "")
    if got == exp:
        st["一致"] += 1
        continue
    if surf in corpus:
        st["既出のため除外"] += 1
        continue
    st["誤り"] += 1
    pool.append((surf, exp, got, p1, src))
for k, v in st.items():
    print(f"  {k:14s}{v:>8,}")
print(
    "  内訳:",
    collections.Counter(p[4] for p in pool).most_common(),
    collections.Counter(p[3] for p in pool).most_common(5),
)

new = collections.Counter()
nex = collections.defaultdict(list)
conf = collections.Counter()
cex = collections.defaultdict(list)
s2 = collections.Counter()
for surf, exp, got, p1, src in pool:
    nf, asg = solve(surf, exp)
    if asg is None:
        s2["整列不可"] += 1
        continue
    s2["新読みを要する語" if nf else "既存候補の選択ミス"] += 1
    if nf:
        for ch, r, free in asg:
            if free:
                new[(ch, r)] += 1
                nex[(ch, r)].append(f"{surf}({exp})")
    else:
        nb, b = solve(surf, got)
        if b is None or len(b) != len(asg):
            continue
        for (ch, ra, _), (_, rb, _) in zip(asg, b):
            if ra != rb and KJ.match(ch):
                conf[(ch, rb, ra)] += 1
                cex[(ch, rb, ra)].append(f"{surf}({exp})")
for k, v in s2.items():
    print(f"  {k:14s}{v:>8,}")


def cov(c, label, f):
    tot = sum(c.values())
    print(f"\n== {label}: 異なり {len(c):,} / 延べ {tot:,} ==")
    cum = 0
    for i, (k, v) in enumerate(c.most_common(), 1):
        cum += v
        if i in (100, 200, 300, 500, 800, 1200):
            print(f"  上位{i:>4}: {cum / tot * 100:.1f}%")
    print("  上位25:")
    for k, v in c.most_common(25):
        print(
            "   ", f"{v:>4}", f(k), "\t例:", "、".join(cex.get(k, nex.get(k, []))[:4])
        )


cov(
    new, "新規に必要な読み候補", "{} = {}".format if 0 else (lambda k: f"{k[0]}={k[1]}")
)
cov(conf, "既存候補内の読み分け対立", lambda k: f"{k[0]}: {k[1]}→{k[2]}")
io.open(DATASET + r"\mining_newreading.tsv", "w", encoding="utf-8").write(
    "".join(
        f"{v}\t{k[0]}\t{k[1]}\t{'、'.join(nex[k][:10])}\n" for k, v in new.most_common()
    )
)
io.open(DATASET + r"\mining_confusion.tsv", "w", encoding="utf-8").write(
    "".join(
        f"{v}\t{k[0]}\t{k[1]}\t{k[2]}\t{'、'.join(cex[k][:10])}\n"
        for k, v in conf.most_common()
    )
)
io.open(DATASET + r"\mining_pool.tsv", "w", encoding="utf-8").write(
    "".join("\t".join(p) + "\n" for p in pool)
)
print(f"\ndataset/ に mining_pool / mining_confusion / mining_newreading を書いた")
