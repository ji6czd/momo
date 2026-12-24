"""mining_pool を JIS第1水準の漢字だけでできた語に絞り、confusion / newreading /
compound_only を作り直す。出力は dataset/mining_*_jis1.tsv（元のファイルは触らない）。
mining_atoms は造語力の集計（09）を通す必要があるのでここでは作らない。"""

import io, csv, collections
from sudachipy import Dictionary, SplitMode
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


j1 = {
    r[0]
    for r in list(csv.reader(io.open(DATASET + r"\JIS1.csv", encoding="utf-8")))[1:]
    if r[3] == "1"
}
pool = [
    l.rstrip("\n").split("\t")
    for l in io.open(DATASET + r"\mining_pool.tsv", encoding="utf-8")
]
fp = [p for p in pool if all(c in j1 for c in p[0] if KJ.match(c))]
print(f"pool {len(pool):,} -> JIS1のみ {len(fp):,}")

new = collections.Counter(); nex = collections.defaultdict(list)
conf = collections.Counter(); cex = collections.defaultdict(list)
for surf, exp, got, pos, src in fp:
    nf, asg = solve(surf, exp)
    if asg is None:
        continue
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

tk = Dictionary(dict="full").tokenizer()
splits = []; units = set()
for surf, exp, got, pos, src in fp:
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
momo = predictor()
pred = {s: momo.predict(s).kana.replace(" ", "") for s in {s for s, _ in units}}
bad = {(s, r) for s, r in units if pred[s] != r}
comp = [
    (surf, exp, got)
    for surf, exp, got, toks in splits
    if not any(u in bad for u in toks)
]


def w(name, text):
    io.open(DATASET + "\\" + name, "w", encoding="utf-8", newline="\n").write(text)


w("mining_pool_jis1.tsv", "".join("\t".join(p) + "\n" for p in fp))
w("mining_newreading_jis1.tsv", "".join(
    f"{v}\t{k[0]}\t{k[1]}\t{'、'.join(nex[k][:10])}\n" for k, v in new.most_common()))
w("mining_confusion_jis1.tsv", "".join(
    f"{v}\t{k[0]}\t{k[1]}\t{k[2]}\t{'、'.join(cex[k][:10])}\n" for k, v in conf.most_common()))
w("mining_compound_only_jis1.tsv", "".join("\t".join(c) + "\n" for c in comp))
print(f"newreading {len(new):,} / confusion {len(conf):,} / compound_only {len(comp):,}")
