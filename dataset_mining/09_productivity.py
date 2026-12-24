"""4. work/atoms.tsv の最小単位を、固有名詞以外の辞書見出し何語に現れるか（造語力）で
順位づけして dataset/mining_atoms.tsv を書く。"""

import io, csv, re, collections
from _paths import *

csv.field_size_limit(10**7)
atoms = [
    l.rstrip("\n").split("\t") for l in io.open(SP + r"\atoms.tsv", encoding="utf-8")
]
aset = {a[1] for a in atoms}
Ls = sorted({len(a) for a in aset})
cnt = collections.Counter()
tot = 0
for path in (r"\small_lex.csv", r"\core_lex.csv"):
    for rec in csv.reader(io.open(LEX_DIR + path, encoding="utf-8", newline="")):
        if len(rec) < 18 or rec[6] == "固有名詞":
            continue
        s = rec[0]
        n = len(s)
        tot += 1
        seen = set()
        for L in Ls:
            if L > n:
                break
            for i in range(n - L + 1):
                sub = s[i : i + L]
                if sub in aset:
                    seen.add(sub)
        for sub in seen:
            cnt[sub] += 1
print("走査した普通語の見出し:", f"{tot:,}")
rows = sorted(
    (
        (cnt.get(a[1], 0), int(a[0]), a[1], a[2], a[3] if len(a) > 3 else "")
        for a in atoms
    ),
    reverse=True,
)
print("\n--- 造語力(固有名詞を除く)上位35 ---")
for c, n, u, r, ex in rows[:35]:
    print(f"  {c:>4}語 (失敗語{n:>3}) {u} = {r}")
for thr in (200, 100, 50, 20, 10, 5):
    print(f"  {thr:>4}語以上: {sum(1 for x in rows if x[0] >= thr):,}")
io.open(DATASET + r"\mining_atoms.tsv", "w", encoding="utf-8").write(
    "".join(f"{c}\t{n}\t{u}\t{r}\t{ex}\n" for c, n, u, r, ex in rows)
)
print("\ndataset/mining_atoms.tsv を書いた")
