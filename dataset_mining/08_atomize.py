"""3. dataset/mining_pool.tsv の失敗語を Sudachi の A 単位に分解し、単独でも誤る
最小単位に責任を帰属させる。work/atoms.tsv と dataset/mining_compound_only.tsv を書く。"""

import io, re, collections
from sudachipy import Dictionary, SplitMode
from _paths import *

tk = Dictionary(dict="full").create()
KJ = re.compile(r"[\u3400-\u9FFF]")
O = set("オコソトノホモヨロヲゴゾドボポョ")
U = set("ウクスツヌフムユルグズヅブプュ")


def longify(r):
    out = []
    for ch in r:
        out.append(
            "ー" if (ch == "ウ" and out and (out[-1] in O or out[-1] in U)) else ch
        )
    return "".join(out)


pool = [
    l.rstrip("\n").split("\t")
    for l in io.open(DATASET + r"\mining_pool.tsv", encoding="utf-8")
]
print("誤り語:", len(pool))
splits = []
units = set()
for surf, exp, got, pos, src in pool:
    try:
        toks = [
            (t.surface(), longify(t.reading_form()))
            for t in tk.tokenize(surf, SplitMode.A)
        ]
    except Exception:
        toks = [(surf, exp)]
    splits.append((surf, exp, got, toks))
    for s, r in toks:
        if len(s) >= 2 and KJ.search(s):
            units.add((s, r))
print(
    "A単位(2文字以上・漢字含む)の異なり:",
    len({s for s, _ in units}),
    "読みまで区別すると",
    len(units),
)

ul = sorted({s for s, _ in units})
momo = predictor()
print(f"{len(ul):,} 単位を単独で予測中…", flush=True)
pred = {s: momo.predict(s).kana.replace(" ", "") for s in ul}
bad = {(s, r) for s, r in units if pred[s] != r}
print("  うち単独でも誤る単位:", len(bad))

explained = collections.Counter()
comp = []
hits = collections.defaultdict(list)
for surf, exp, got, toks in splits:
    culprits = [(s, r) for s, r in toks if (s, r) in bad]
    if culprits:
        explained[
            "それ自身が最小単位" if len(toks) == 1 else "下位単位で説明できる"
        ] += 1
        for c in culprits:
            hits[c].append(f"{surf}({exp})")
    else:
        explained["複合固有(連濁・音便・単漢字の読み分け)"] += 1
        comp.append((surf, exp, got))
for k, v in explained.items():
    print(f"  {k:28s}{v:>8,}")

atoms = sorted(((len(v), s, r) for (s, r), v in hits.items()), reverse=True)
print("\n書くべき最小単位:", len(atoms))
cum = 0
tot = sum(a[0] for a in atoms)
for i, a in enumerate(atoms, 1):
    cum += a[0]
    if i in (100, 300, 500, 1000, 2000, 3000):
        print(f"  上位{i:>4}: 説明できる語の {cum / tot * 100:.1f}%")
print("\n--- 波及の大きい単位 上位30 ---")
for n, u, r in atoms[:30]:
    print(f"  {n:>4} {u} = {r}\t例: {'、'.join(hits[(u, r)][:3])}")
io.open(SP + r"\atoms.tsv", "w", encoding="utf-8").write(
    "".join(f"{n}\t{u}\t{r}\t{'、'.join(hits[(u, r)][:10])}\n" for n, u, r in atoms)
)
io.open(DATASET + r"\mining_compound_only.tsv", "w", encoding="utf-8").write(
    "".join("\t".join(c) + "\n" for c in comp)
)
print("\nwork/atoms.tsv と dataset/mining_compound_only.tsv を書いた")
