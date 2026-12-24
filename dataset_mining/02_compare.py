import io, re, sys, collections
from _paths import *

O_ROW = "オコソトノホモヨロヲゴゾドボポショチョニョヒョミョリョギョジョビョピョキョ"


def longify(r):
    # オ段+ウ -> オ段+ー, ウ段+ウ -> ウ段+ー
    out = []
    O = set("オコソトノホモヨロヲゴゾドボポョ")
    U = set("ウクスツヌフムユルグズヅブプュ")
    for ch in r:
        if ch == "ウ" and out and (out[-1] in O or out[-1] in U):
            out.append("ー")
        else:
            out.append(ch)
    return "".join(out)


KANSUJI = set("一二三四五六七八九十百千万億兆〇零")
rows = [
    l.rstrip("\n").split("\t") for l in io.open(SP + r"\cand_all.tsv", encoding="utf-8")
]
preds = [l.rstrip("\n") for l in io.open(SP + r"\pred_large.txt", encoding="utf-8")]
assert len(rows) == len(preds)

# corpus coverage
corpus = io.open(DATASET + r"\basic_raw.tsv", encoding="utf-8").read()
corpus_src = "\n".join(l.split("\t")[0] for l in corpus.splitlines() if l)

stat = collections.Counter()
hits = []
for (cost, surf, read, p1, p2, st), pred in zip(rows, preds):
    p = pred.replace(" ", "").replace("　", "")
    exp = longify(read)
    has_num = any(c in KANSUJI for c in surf)
    stat["all"] += 1
    if has_num:
        stat["kansuji"] += 1
    ok = p == exp
    if ok:
        stat["match"] += 1
    else:
        stat["mismatch"] += 1
        if has_num:
            stat["mismatch_kansuji"] += 1
        else:
            hits.append((int(cost), surf, exp, p, p1, p2, st, surf in corpus_src))
for k, v in sorted(stat.items()):
    print(f"{k:20s} {v:>8,}")
print()
print("mismatch(漢数字除く):", len(hits))
in_corpus = sum(1 for h in hits if h[7])
print("  うち basic_raw に既出:", in_corpus)
hits = [h for h in hits if not h[7]]
print("  未出現のみ:", len(hits))
hits.sort()
for thr in (6000, 8000, 10000, 11000, 12000, 14000, 16000, 99999):
    print(f"  cost<={thr}: {sum(1 for h in hits if h[0] <= thr):,}")
io.open(SP + r"\miss.tsv", "w", encoding="utf-8").write(
    "".join(
        f"{c}\t{s}\t{e}\t{p}\t{p1}\t{p2}\t{st}\n" for c, s, e, p, p1, p2, st, _ in hits
    )
)
print("\n--- 低コスト(高頻度)の失敗例 40 ---")
for h in hits[:40]:
    print(f"  {h[0]:>6} {h[1]}\t期待={h[2]}\t予測={h[3]}\t{h[4]}/{h[5]}")
